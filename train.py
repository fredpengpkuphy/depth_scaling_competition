"""主实验训练：固定评估数据、CSV 曲线；可选 checkpoint 与续训。"""
import argparse
import csv
import hashlib
import json
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
import torch
from data_sample import DataConfig, MarkovSampler
from markov_tensor import sample_transition_tensor
from model import ModelConfig, Transformer


# 数据和模型的详细字段说明见对应文件开头。
DATA = DataConfig(C=10, p=1, alpha=1., K=8, sequence_length=256,
                  batch_size=128, bos_token=False)
MODEL = ModelConfig(d_model=64, n_layers=2, n_heads=1, d_ff=256,
                    mlp_depth=1, one_hot=False, rope=True, dropout=0.,
                    bias=False, norm_affine=False, final_norm=True)


@dataclass
class TrainConfig:
    training_mode: str = "autoregressive"  # 或 unautoregressive：仅末位 loss
    steps: int = 1_000_000
    lr: float = 1e-3
    weight_decay: float = 1e-3
    beta1: float = .9
    beta2: float = .95
    seed: int = 0                  # 跨 K 共用模型初始化和训练采样种子
    data_seed: int = 0             # 跨 K 共用母任务池种子
    eval_seed: int = 1             # 独立、固定的评估数据种子
    pool_size: int = 1024          # 每组抽相同大小母池再取前 K 个；>=最大 K
    eval_in_sequences: int = 0     # 0：按论文使用 8K 条
    eval_ood_sequences: int = 2048
    eval_batch_size: int = 128
    eval_every: int = 10           # 评估并写入 CSV 的步数间隔
    print_every: int = 100         # 只打印 in/OOD loss
    save_checkpoints: bool = False # 默认不保存任何模型文件
    save_every: int = 1000         # 开启保存后，每1000步保留一份 checkpoint
    threads: int = 4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    output: Path = Path(__file__).parent / "runs" / "default"
    resume: bool = False


TRAIN = TrainConfig()


def parse_args():
    defaults = {**asdict(MODEL), **asdict(DATA), **asdict(TRAIN)}
    parser = argparse.ArgumentParser(description=__doc__)
    for name, value in defaults.items():
        option = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(option, default=value, action=argparse.BooleanOptionalAction)
        else:
            kind = (lambda s: None if s.lower() in ("inf", "none") else int(s)) if name == "K" else type(value)
            choices = ("autoregressive", "unautoregressive") if name == "training_mode" else None
            parser.add_argument(option, default=value, type=kind, choices=choices)
    return parser.parse_args()


def config_from_args(cls, args):
    return cls(**{f.name: getattr(args, f.name) for f in fields(cls)})


def fingerprint(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def save(value, path):
    """原子覆盖，防止写入中断损坏上次的 checkpoint。"""
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def make_data(data, args):
    """母池采样形状和 seed 均相同，因此各 K 使用严格嵌套的任务池。"""
    torch.manual_seed(args.data_seed)
    pool = None if data.K is None else sample_transition_tensor(
        data.C, data.p, data.alpha, args.pool_size)
    sampler = MarkovSampler(data, pool)
    cpu = MarkovSampler(replace(data, device="cpu"), pool)
    torch.manual_seed(args.eval_seed)
    # 必须先抽 OOD：使它不依赖 K 和池内评估样本数。
    ood = cpu.get_batch(args.eval_ood_sequences, fresh=True)
    count = args.eval_in_sequences or (8 * data.K if data.K is not None else args.eval_ood_sequences)
    return sampler, {"in_pool": cpu.get_batch(count), "fresh_DT": ood}


@torch.no_grad()
def evaluate(model, datasets, batch_size, training_mode="autoregressive"):
    """固定评估集，分批计算加权 CE，不改变模型或训练随机流。"""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    losses = {}
    for name, (x, y) in datasets.items():
        total = 0.
        for start in range(0, len(x), batch_size):
            xb, yb = x[start:start+batch_size].to(device), y[start:start+batch_size].to(device)
            total += model(xb, yb, training_mode=training_mode)[1].item() * len(xb)
        losses[name] = total / len(x)
    model.train(was_training)
    return losses


def main():
    a = parse_args()
    if min(a.steps, a.eval_every, a.eval_ood_sequences, a.eval_batch_size,
           a.save_every, a.print_every, a.threads, a.pool_size) < 1 or a.eval_in_sequences < 0:
        raise ValueError("Training/evaluation counts must be positive")
    if a.K is not None and a.K > a.pool_size:
        raise ValueError("pool_size must be >= K")
    torch.set_num_threads(a.threads)
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError("Output is not empty; use --resume or a new --output")
    a.output.mkdir(parents=True, exist_ok=True)
    states = a.output / "checkpoints"
    if a.save_checkpoints:
        states.mkdir(exist_ok=True)
    latest = a.output / "latest.pt"
    restored = torch.load(latest, map_location="cpu", weights_only=False) if a.resume else None
    if restored:
        for name, value in vars(a).items():
            if name not in ("resume", "device", "output", "print_every", "eval_every", "save_every", "save_checkpoints") and restored["args"][name] != value:
                raise ValueError(f"Cannot change {name} while resuming")
    data, config = config_from_args(DataConfig, a), config_from_args(ModelConfig, a)
    sampler, datasets = make_data(data, a)
    torch.manual_seed(a.seed)
    model = Transformer(config).to(a.device)
    groups = [dict(params=[p for p in model.parameters() if p.ndim >= 2], weight_decay=a.weight_decay),
              dict(params=[p for p in model.parameters() if p.ndim < 2], weight_decay=0.)]
    optimizer = torch.optim.AdamW(groups, lr=a.lr, betas=(a.beta1, a.beta2))
    if not restored:
        metadata = dict(args=vars(a), model=asdict(config), data=asdict(data),
                        eval_sizes={k: len(v[0]) for k, v in datasets.items()},
                        task_pool_hash=fingerprint(sampler.pool) if sampler.pool is not None else None,
                        ood_hash=fingerprint(datasets["fresh_DT"][0]),
                        initial_model_hash=fingerprint(torch.cat([p.detach().flatten().cpu() for p in model.parameters()])))
        (a.output / "config.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    torch.manual_seed(a.seed)  # 初始化与训练采样使用独立、可重复的随机流
    start, elapsed = 0, 0.
    if restored:
        model.load_state_dict(restored["model"])
        optimizer.load_state_dict(restored["optimizer"])
        torch.set_rng_state(restored["rng"])
        if restored["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(restored["cuda_rng"])
        start, elapsed = restored["step"], restored["elapsed_seconds"]
    loss_path = a.output / "loss.csv"
    columns = ["step", "train_ce", "in_pool", "fresh_DT", "elapsed_seconds"]
    rows = []
    if restored:
        with loss_path.open(newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if int(r["step"]) <= start]
    with loss_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    clock = time.perf_counter()

    def show(step, metrics):
        print(f"Step {step:>7} | in: {metrics['in_pool']:.6f} | ood: {metrics['fresh_DT']:.6f}", flush=True)

    def record(step, train_loss):
        metrics = evaluate(model, datasets, a.eval_batch_size, a.training_mode)
        seconds = elapsed + time.perf_counter()-clock
        if step == 0 or step == a.steps or step % a.print_every == 0:
            show(step, metrics)
        with loss_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([step, train_loss, metrics["in_pool"], metrics["fresh_DT"], seconds])

    if not restored:
        record(0, "")
    for step in range(start+1, a.steps+1):
        optimizer.zero_grad(set_to_none=True)
        loss = model(*sampler.get_batch(), training_mode=a.training_mode)[1]
        loss.backward()
        optimizer.step()
        if step % a.eval_every == 0 or step == a.steps:
            record(step, loss.item())
        elif step % a.print_every == 0:
            show(step, evaluate(model, datasets, a.eval_batch_size, a.training_mode))
        if a.save_checkpoints and (step % a.save_every == 0 or step == a.steps):
            checkpoint = dict(step=step, model=model.state_dict(), optimizer=optimizer.state_dict(),
                      args=vars(a), task_pool=sampler.pool, model_config=asdict(config),
                      data_config=asdict(data), rng=torch.get_rng_state(),
                      cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                      elapsed_seconds=elapsed+time.perf_counter()-clock)
            save(checkpoint, latest)
            if step % a.save_every == 0:
                save(dict(step=step, model=model.state_dict()), states / f"step_{step:07d}.pt")
    (a.output / "completed.json").write_text(json.dumps(dict(step=a.steps,
        elapsed_seconds=elapsed+time.perf_counter()-clock)), encoding="utf-8")


if __name__ == "__main__":
    main()
