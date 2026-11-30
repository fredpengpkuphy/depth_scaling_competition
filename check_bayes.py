"""直接运行：采样 Markov 数据，核对 Figure A1 的 K/N 扫描与 loss level。"""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import argparse
import csv
import json
import math
import torch
from bayes import BayesConfig, BayesPredictors, cross_entropy, entropy_levels, policy_kl
from data_sample import DataConfig, MarkovSampler
from markov_tensor import sample_transition_tensor, stationary_context, sample_sequences


@dataclass
class CheckConfig:
    C: int = 10
    p: int = 1                 # --p 2 可检查六种参考算法
    alpha: float = 1.0
    seeds: int = 8             # 与 Figure A1 相同，误差条按独立任务集合计算
    sequences: int = 1024      # 每个任务集合的 Monte Carlo 序列数
    batch_size: int = 64
    K_values: tuple = (8, 32, 128, 512, 1024)
    N_values: tuple = (1, 4, 16, 64, 256, 1024)
    fixed_N: int = 256         # K 扫描：autoregressive
    fixed_K: int = 128         # N 扫描：仅末位
    threads: int = 4
    output: Path = Path(__file__).parent / "results" / "bayes"


CONFIG = CheckConfig()


def check_formulas():
    """手算短序列核对后验、归一化、chunk 边界和两种 loss。"""
    T = torch.tensor([[[.8, .2], [.3, .7]], [[.4, .6], [.9, .1]]], dtype=torch.float64)
    predictor = BayesPredictors(T)
    x = torch.tensor([[0, 1, 0]])
    pred = predictor.predict(x)
    pi = predictor.pi
    for n in range(1, 4):
        s = x[0, :n]
        w1 = pi[:, s].prod(-1)
        w2 = pi[:, s[0]].clone()
        for i in range(1, n):
            w2 *= T[:, s[i-1], s[i]]
        for name, w in (("1-Mem", w1), ("2-Mem", w2)):
            expected = (w[:, None] * T[:, s[-1]]).sum(0) / w.sum()
            torch.testing.assert_close(pred[name][0, n-1], expected)
    torch.testing.assert_close(pred["1-Gen"][0, -1], torch.tensor([3/5, 2/5], dtype=T.dtype))
    torch.testing.assert_close(pred["2-Gen"][0, -1], torch.tensor([1/3, 2/3], dtype=T.dtype))
    predictor.config.chunk_size = 1
    for name, value in predictor.predict(x).items():
        torch.testing.assert_close(value, pred[name])
        torch.testing.assert_close(value.sum(-1), torch.ones(1, 3, dtype=T.dtype))
    y = torch.tensor([[1, 0, 1]])
    policy = pred["2-Gen"]
    expected = -policy[0, torch.arange(3), y[0]].log()
    torch.testing.assert_close(cross_entropy(policy, y), expected.mean())
    torch.testing.assert_close(cross_entropy(policy, y, "unautoregressive"), expected[-1])
    torch.testing.assert_close(policy_kl(policy, policy.log()), torch.tensor(0., dtype=T.dtype), atol=1e-14, rtol=0)
    print("PASS: hand-computed posteriors, count policies, normalization, chunk invariance", flush=True)


@torch.no_grad()
def measure(pool, N, mode, c, fresh=False):
    sampler = MarkovSampler(DataConfig(C=c.C, p=c.p, K=None, alpha=c.alpha))
    sampler.pool = pool
    predictor = BayesPredictors(pool, BayesConfig(alpha=c.alpha))
    sampler.stationary = predictor.pi
    total = {}
    for start in range(0, c.sequences, c.batch_size):
        B = min(c.batch_size, c.sequences-start)
        if fresh:
            # 新核仅用于生成/评估；Mem 的 predictor 始终只持有训练池。
            tasks = sampler.draw_kernels(B)
            seq = sample_sequences(tasks, N + 1, stationary_context(tasks))
            x, y = seq[:, :-1], seq[:, 1:]
            for name, value in entropy_levels(tasks).items():
                total[name] = total.get(name, 0.) + value * B / c.sequences
        else:
            x, y = sampler.get_batch(B, N)
        for name, policy in predictor.predict(x).items():
            loss = cross_entropy(policy, y, mode).item()
            total[name] = total.get(name, 0.) + loss * B / c.sequences
    return total if fresh else {**total, **entropy_levels(pool)}


def main(ood=False, p=None):
    c = replace(CONFIG, p=CONFIG.p if p is None else p)
    if c.p < 1:
        raise ValueError("p must be positive")
    if c.p > 1:
        c.output = c.output / f"p{c.p}"
    torch.set_num_threads(c.threads)
    check_formulas()
    rows = []
    for seed in range(c.seeds):
        torch.manual_seed(seed)
        # 嵌套任务集合，与论文的 K 扫描一致。
        pool = sample_transition_tensor(c.C, c.p, c.alpha, max(*c.K_values, c.fixed_K))
        for axis, values in (("K", c.K_values), ("N", c.N_values)):
            for value in values:
                K, N = (value, c.fixed_N) if axis == "K" else (c.fixed_K, value)
                mode = "autoregressive" if axis == "K" else "unautoregressive"
                if ood:
                    # 同一 seed/N 的 K 扫描共用 OOD 数据，独立于训练池。
                    torch.manual_seed(100_000 + seed * 10_000 + N)
                metrics = measure(pool[:K], N, mode, c, fresh=ood)
                rows.append(dict(axis=axis, value=value, seed=seed, K=K, N=N, **metrics))
        print(f"Completed task ensemble {seed+1}/{c.seeds}", flush=True)
    if ood:
        c.output = c.output / "ood"
    c.output.mkdir(parents=True, exist_ok=True)
    with (c.output / "samples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for axis, values in (("K", c.K_values), ("N", c.N_values)):
        for value in values:
            group = [r for r in rows if r["axis"] == axis and r["value"] == value]
            names = ([f"{r}-{kind}" for kind in ("Gen", "Mem") for r in range(1, c.p+2)]
                     + ["oracle"] + [f"{r}-Gen_limit" for r in range(1, c.p+2)])
            for name in names:
                v = torch.tensor([r[name] for r in group], dtype=torch.float64)
                summary.append(dict(axis=axis, value=value, predictor=name, mean=v.mean().item(),
                    se=v.std().item()/math.sqrt(len(v)) if len(v) > 1 else 0.))
    with (c.output / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    settings = asdict(c)
    settings["split"] = "fresh_DT" if ood else "in_pool"
    settings["output"] = str(c.output)
    (c.output / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    plot(summary, c, ood)
    for r in summary:
        if r["axis"] == "K":
            print(f"K={r['value']:4} {r['predictor']:12} {r['mean']:.5f} +/- {r['se']:.5f}")


def plot(summary, c, ood=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    palette = plt.get_cmap("tab20")
    names = [f"{r}-{kind}" for kind in ("Gen", "Mem") for r in range(1, c.p+2)]
    colors = {name: palette(i % 20) for i, name in enumerate(names)}
    for ax, axis in zip(axes, ("K", "N")):
        for name, color in colors.items():
            group = [r for r in summary if r["axis"] == axis and r["predictor"] == name]
            ax.errorbar([r["value"] for r in group], [r["mean"] for r in group],
                        yerr=[r["se"] for r in group], label=name, color=color, capsize=3)
        ax.axhline(math.log(c.C), color="black", ls=":", label="Uniform")
        ax.set_xscale("log")
        ax.set_xlabel(axis)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Cross-entropy (nats)")
    axes[0].set_title(f"Autoregressive, N={c.fixed_N}")
    axes[1].set_title(f"Last-position, K={c.fixed_K}")
    axes[1].legend()
    split = "OOD: fresh D_T" if ood else "ID: training pool (Figure A1 check)"
    fig.suptitle(f"{split}; {c.seeds} ensembles x {c.sequences} sequences; error bars = SE")
    fig.tight_layout()
    fig.savefig(c.output / "comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ood", action="store_true", help="Evaluate fresh D_T tasks; Mem uses training pool")
    parser.add_argument("--p", type=int, default=CONFIG.p, help="Markov order")
    args = parser.parse_args()
    main(ood=args.ood, p=args.p)
