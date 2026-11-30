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
    print_every: int = 100         # in/OOD loss；BOS监测时附各层平均注意力
    record_bos_attention: bool = True  # 仅 BOS 实验生效，记录所有层/head/非BOS位置
    bos_attention_every: int = 100     # 注意力 CSV 间隔，须为 eval_every 的整数倍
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
def evaluate(model, datasets, batch_size, training_mode="autoregressive", bos_attention=None):
    """固定评估集，分批计算加权 CE，不改变模型或训练随机流。"""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    losses = {}
    attention = [block.attn for block in model.blocks]
    previous = [layer.record_bos for layer in attention]
    try:
        for layer in attention:
            layer.record_bos = bos_attention is not None
        for name, (x, y) in datasets.items():
            if bos_attention is not None and (not model.config.bos_token or
                                               x.shape[1] < 2 or not (x[:, 0] == model.config.C).all()):
                raise ValueError("BOS monitoring requires BOS at position 0 and at least one later position")
            total, weights = 0., None
            for start in range(0, len(x), batch_size):
                xb, yb = x[start:start+batch_size].to(device), y[start:start+batch_size].to(device)
                total += model(xb, yb, training_mode=training_mode)[1].item() * len(xb)
                if bos_attention is not None:
                    batch = torch.stack([layer.bos_attention.double().sum(0).cpu() for layer in attention])
                    weights = batch if weights is None else weights + batch
            losses[name] = total / len(x)
            if bos_attention is not None:
                bos_attention[name] = weights / len(x)  # (layer,head,N-1)，按序列平均
    finally:
        for layer, enabled in zip(attention, previous):
            layer.record_bos, layer.bos_attention = enabled, None
        model.train(was_training)
    return losses


def main():
    a = parse_args()
    if min(a.steps, a.eval_every, a.eval_ood_sequences, a.eval_batch_size,
           a.save_every, a.print_every, a.threads, a.pool_size) < 1 or a.eval_in_sequences < 0:
        raise ValueError("Training/evaluation counts must be positive")
    if a.K is not None and a.K > a.pool_size:
        raise ValueError("pool_size must be >= K")
    monitor_bos = a.bos_token and a.record_bos_attention
    if monitor_bos and (a.sequence_length < 2 or a.bos_attention_every < 1 or
                        a.bos_attention_every % a.eval_every):
        raise ValueError("BOS monitoring needs N>=2 and bos_attention_every divisible by eval_every")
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
            if name not in ("resume", "device", "output", "print_every", "eval_every", "save_every", "save_checkpoints",
                            "record_bos_attention", "bos_attention_every") and restored["args"][name] != value:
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
    bos_path = a.output / "bos_attention.csv"
    if monitor_bos:
        columns = ["step", "split", "layer", "head", "mean"] + [f"pos_{i}" for i in range(1, a.sequence_length)]
        rows = []
        if restored and bos_path.exists():
            with bos_path.open(newline="", encoding="utf-8") as f:
                rows = [r for r in csv.DictReader(f) if int(r["step"]) <= start]
        with bos_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    clock = time.perf_counter()

    def show(step, metrics, attention=None):
        message = f"Step {step:>7} | in: {metrics['in_pool']:.6f} | ood: {metrics['fresh_DT']:.6f}"
        if attention:
            for split, label in (("in_pool", "in"), ("fresh_DT", "ood")):
                values = attention[split].mean((1, 2)).tolist()
                message += f" | BOS {label}: [" + ", ".join(f"{v:.4f}" for v in values) + "]"
        print(message, flush=True)

    def record(step, train_loss):
        attention = {} if monitor_bos and (step in (0, a.steps) or step % a.bos_attention_every == 0) else None
        metrics = evaluate(model, datasets, a.eval_batch_size, a.training_mode, attention)
        seconds = elapsed + time.perf_counter()-clock
        if step == 0 or step == a.steps or step % a.print_every == 0:
            show(step, metrics, attention)
        with loss_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([step, train_loss, metrics["in_pool"], metrics["fresh_DT"], seconds])
        if attention:
            with bos_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                for split, weights in attention.items():
                    for layer, heads in enumerate(weights, 1):
                        for head, values in enumerate(heads, 1):
                            writer.writerow([step, split, layer, head, f"{values.mean():.8g}",
                                             *[f"{v:.8g}" for v in values.tolist()]])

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
