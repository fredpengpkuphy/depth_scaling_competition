"""固定有限 x/B 池的 few-shot 向量回归；只优化末尾 q 个 query 的 MSE。"""
import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import torch
from linear_regression import RegressionDataConfig, RegressionSampler
from model_regression import RegressionModelConfig, RegressionTransformer
from train import config_from_args, fingerprint, save


# C 是输入池大小、K 是任务矩阵数；N 是 demonstrations 数，总长度 N+q。
DATA = RegressionDataConfig(d=32, C=1000, K=128, N=64, q=1,
                            a=0., b=0., x_scale=1., beta_scale=1.,
                            x_seed=0, beta_seed=1, batch_size=128)
MODEL = RegressionModelConfig(d_model=64, n_layers=2, n_heads=1, d_ff=256,
                              mlp_depth=1, rope=True, dropout=0., bias=False)


@dataclass
class RegressionTrainConfig:
    steps: int = 1_000_000
    lr: float = 1e-3
    weight_decay: float = 1e-3
    beta1: float = .9
    beta2: float = .95
    seed: int = 0                   # 模型初始化及训练采样
    eval_seed: int = 2              # 与 beta_seed 不同，避免 OOD 复用训练 B
    eval_in_sequences: int = 0      # 0：8K 条固定池内评估序列
    eval_ood_sequences: int = 2048  # 固定新 B，同一个 x 池
    eval_batch_size: int = 128
    eval_every: int = 10            # CSV 记录间隔
    print_every: int = 100
    save_checkpoints: bool = False
    save_every: int = 1000
    threads: int = 4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    output: Path = Path(__file__).parent / "runs" / "regression_default"
    resume: bool = False


TRAIN = RegressionTrainConfig()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, value in {**asdict(MODEL), **asdict(DATA), **asdict(TRAIN)}.items():
        option = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(option, default=value, action=argparse.BooleanOptionalAction)
        else:
            parser.add_argument(option, default=value, type=type(value))
    return parser.parse_args()


@torch.no_grad()
def evaluate(model, datasets, batch_size):
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    result = {}
    for name, (tokens, targets) in datasets.items():
        total = 0.
        for i in range(0, len(tokens), batch_size):
            x, y = tokens[i:i+batch_size].to(device), targets[i:i+batch_size].to(device)
            total += model(x, y)[1].item() * len(x)
        result[name] = total / len(tokens)
    model.train(was_training)
    return result


def main():
    a = parse_args()
    if min(a.steps, a.eval_ood_sequences, a.eval_batch_size, a.eval_every,
           a.print_every, a.save_every, a.threads) < 1 or a.eval_in_sequences < 0:
        raise ValueError("Training/evaluation counts must be positive")
    if a.eval_seed == a.beta_seed:
        raise ValueError("eval_seed must differ from beta_seed to keep OOD tasks independent")
    torch.set_num_threads(a.threads)
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError("Output is not empty; use --resume or a new --output")
    latest, loss_path = a.output / "latest.pt", a.output / "loss.csv"
    restored = torch.load(latest, map_location="cpu", weights_only=False) if a.resume else None
    if restored:
        for name, value in vars(a).items():
            if name not in ("resume", "device", "output", "print_every", "eval_every", "save_every", "save_checkpoints"):
                if restored["args"][name] != value:
                    raise ValueError(f"Cannot change {name} while resuming")
    data, config = config_from_args(RegressionDataConfig, a), config_from_args(RegressionModelConfig, a)
    sampler = RegressionSampler(data)
    cpu = RegressionSampler(replace(data, device="cpu"))
    torch.manual_seed(a.eval_seed)
    # OOD 先采，保证它不依赖 K、模型深度和池内评估条数。
    ood = cpu.get_batch(a.eval_ood_sequences, fresh=True)
    datasets = dict(in_pool=cpu.get_batch(a.eval_in_sequences or 8*a.K), fresh_B=ood)
    torch.manual_seed(a.seed)
    model = RegressionTransformer(config).to(a.device)
    groups = [dict(params=[p for p in model.parameters() if p.ndim >= 2], weight_decay=a.weight_decay),
              dict(params=[p for p in model.parameters() if p.ndim < 2], weight_decay=0.)]
    optimizer = torch.optim.AdamW(groups, lr=a.lr, betas=(a.beta1, a.beta2))
    a.output.mkdir(parents=True, exist_ok=True)
    states = a.output / "checkpoints"
    if a.save_checkpoints:
        states.mkdir(exist_ok=True)
    if not restored:
        metadata = dict(args=vars(a), model=asdict(config), data=asdict(data),
                        x_pool_hash=fingerprint(sampler.x_pool), beta_pool_hash=fingerprint(sampler.beta_pool),
                        ood_input_hash=fingerprint(ood[0]), ood_target_hash=fingerprint(ood[1]),
                        initial_model_hash=fingerprint(torch.cat([p.detach().flatten().cpu() for p in model.parameters()])),
                        eval_sizes={k: len(v[0]) for k, v in datasets.items()})
        (a.output / "config.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    torch.manual_seed(a.seed)
    start, elapsed = 0, 0.
    if restored:
        model.load_state_dict(restored["model"])
        optimizer.load_state_dict(restored["optimizer"])
        torch.set_rng_state(restored["rng"])
        if restored["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(restored["cuda_rng"])
        start, elapsed = restored["step"], restored["elapsed_seconds"]
    columns = ["step", "train_mse", "in_pool", "fresh_B", "elapsed_seconds"]
    rows = []
    if restored:
        with loss_path.open(newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if int(r["step"]) <= start]
    with loss_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    clock = time.perf_counter()

    def record(step, train_loss, write=True):
        metrics = evaluate(model, datasets, a.eval_batch_size)
        if step == 0 or step == a.steps or step % a.print_every == 0:
            print(f"Step {step:>7} | in: {metrics['in_pool']:.6f} | ood: {metrics['fresh_B']:.6f}", flush=True)
        if write:
            with loss_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([step, train_loss, metrics["in_pool"], metrics["fresh_B"],
                                       elapsed+time.perf_counter()-clock])

    if not restored:
        record(0, "")
    for step in range(start+1, a.steps+1):
        optimizer.zero_grad(set_to_none=True)
        loss = model(*sampler.get_batch())[1]
        loss.backward()
        optimizer.step()
        if step % a.eval_every == 0 or step == a.steps:
            record(step, loss.item())
        elif step % a.print_every == 0:
            record(step, loss.item(), write=False)
        if a.save_checkpoints and (step % a.save_every == 0 or step == a.steps):
            save(dict(step=step, model=model.state_dict(), optimizer=optimizer.state_dict(),
                      args=vars(a), data_config=asdict(data), model_config=asdict(config),
                      rng=torch.get_rng_state(),
                      cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                      elapsed_seconds=elapsed+time.perf_counter()-clock), latest)
            if step % a.save_every == 0:
                save(dict(step=step, model=model.state_dict()), states / f"step_{step:07d}.pt")
    (a.output / "completed.json").write_text(json.dumps(dict(step=a.steps,
        elapsed_seconds=elapsed+time.perf_counter()-clock)), encoding="utf-8")


if __name__ == "__main__":
    main()
