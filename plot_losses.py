"""为 runs 中的 Markov 实验画 in/OOD loss 和同评估集的 Bayes 参考水平线。"""
import argparse
import csv
import json
import math
import hashlib
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bayes import BayesConfig, BayesPredictors, cross_entropy
from data_sample import DataConfig
from markov_tensor import sample_transition_tensor, stationary_context, sample_sequences
from train import config_from_args, fingerprint, make_data


# 只影响参考计算的内存/速度，不改变评估数据或算法定义。
ROOT = Path(__file__).parent / "runs"
BATCH_SIZE = 32
CHUNK_SIZE = 32
TASK_CHUNK_SIZE = 8
THREADS = 4
COLORS = {"1-Gen": "#2c9c45", "2-Gen": "#2878b5", "3-Gen": "#159c9c",
          "4-Gen": "#6b8e23", "5-Gen": "#607d8b", "6-Gen": "#183c72",
          "1-Mem": "#e58919", "2-Mem": "#d74742", "3-Mem": "#9361ad",
          "4-Mem": "#bd6791", "5-Mem": "#99582a", "6-Mem": "#631b71"}
NOTE = "Raw evaluation losses; step 0 omitted. Gen: count-smoothed; lower-order Mem: projected likelihood."


def load_runs(root):
    runs = []
    for path in sorted(root.rglob("config.json")):
        config = json.loads(path.read_text(encoding="utf-8"))
        args = config.get("args", {})
        loss_path = path.with_name("loss.csv")
        if "p" not in args or not loss_path.exists():
            continue
        with loss_path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        steps = np.array([int(r["step"]) for r in rows])
        losses = {key: np.array([float(r[key]) for r in rows]) for key in ("in_pool", "fresh_DT")}
        if len(steps) == 0 or (np.diff(steps) <= 0).any() or any(not np.isfinite(v).all() for v in losses.values()):
            raise ValueError(f"Invalid loss history: {loss_path}")
        if args.get("bos_token", False):
            raise ValueError(f"BOS reference not supported: {path.parent}")
        runs.append(dict(path=path.parent, config=config, args=args, steps=steps, losses=losses))
    return runs


def data_key(run):
    keys = ("C", "p", "K", "alpha", "sequence_length", "bos_token", "pool_size", "data_seed",
            "eval_seed", "eval_in_sequences", "eval_ood_sequences", "training_mode")
    return json.dumps({key: run["args"].get(key) for key in keys}, sort_keys=True)


def tensor_hash(tensor):
    # 与 train.fingerprint 相同的字节哈希，不复制数 GB 的核。
    return hashlib.sha256(memoryview(tensor.contiguous().numpy()).cast("B")).hexdigest()


def draw_pool(args, count):
    pool = torch.empty((count,) + (args.C,) * (args.p+1))
    for i in range(0, count, TASK_CHUNK_SIZE):
        stop = min(i+TASK_CHUNK_SIZE, count)
        pool[i:stop] = sample_transition_tensor(args.C, args.p, args.alpha, stop-i)
    return pool


def stationary_chunks(pool):
    pi = torch.empty(len(pool), pool.shape[-1]**(pool.ndim-2))
    for i in range(0, len(pool), TASK_CHUNK_SIZE):
        stop = min(i+TASK_CHUNK_SIZE, len(pool))
        pi[i:stop] = stationary_context(pool[i:stop])
    return pi


@lru_cache(maxsize=1)
def large_order_ood(C, p, alpha, seed, count, length):
    """跨K复用相同OOD数据和抽样后的RNG状态，仅缓存小型序列。"""
    torch.manual_seed(seed)
    fresh_pool = draw_pool(SimpleNamespace(C=C, p=p, alpha=alpha), count)
    seq = sample_sequences(fresh_pool, length+1, stationary_chunks(fresh_pool))
    ood = (seq[:, :-1].contiguous(), seq[:, 1:].contiguous())
    return ood, torch.get_rng_state()


def large_order_data(args):
    """保持原 RNG 顺序；避免复制每条 ID 序列对应的完整高阶核。"""
    ood, eval_state = large_order_ood(args.C, args.p, args.alpha, args.eval_seed,
                                     args.eval_ood_sequences, args.sequence_length)
    torch.manual_seed(args.data_seed)
    pool = draw_pool(args, args.K)  # 母池前 K 个；下方哈希验证完全一致。
    pi = stationary_chunks(pool)
    torch.set_rng_state(eval_state)
    count = args.eval_in_sequences or 8*args.K
    ids = torch.randint(args.K, (count,))
    history = torch.multinomial(pi[ids], 1).squeeze(-1)
    del pi
    tokens = [(history // args.C**i) % args.C for i in reversed(range(args.p))]
    weights = pool.reshape(args.K, args.C**args.p, args.C)
    for _ in range(max(0, args.sequence_length+1-args.p)):
        nxt = torch.multinomial(weights[ids, history], 1).squeeze(-1)
        tokens.append(nxt)
        history = (history % args.C**(args.p-1))*args.C + nxt
    seq = torch.stack(tokens[:args.sequence_length+1], 1)
    return SimpleNamespace(pool=pool), dict(in_pool=(seq[:, :-1].contiguous(), seq[:, 1:].contiguous()), fresh_DT=ood)


@torch.no_grad()
def reference_levels(run):
    args = SimpleNamespace(**{**run["args"], "device": "cpu"})
    sampler, datasets = (large_order_data(args) if args.C**(args.p+1) >= 100_000 else
                         make_data(config_from_args(DataConfig, args), args))
    hashes = dict(task_pool_hash=tensor_hash(sampler.pool), ood_hash=fingerprint(datasets["fresh_DT"][0]))
    for key, value in hashes.items():
        if run["config"].get(key) != value:
            raise ValueError(f"Cannot reconstruct exact {key}: {run['path']}")
    print("  Dataset hashes verified; computing policies", flush=True)
    reference = BayesPredictors(sampler.pool, BayesConfig(alpha=args.alpha, chunk_size=CHUNK_SIZE,
                                                        task_chunk_size=TASK_CHUNK_SIZE))
    levels = {}
    for split, (x, y) in datasets.items():
        print(f"  {split}: {len(x)} sequences", flush=True)
        per_sequence = {}
        for i in range(0, len(x), BATCH_SIZE):
            policies = reference.predict(x[i:i+BATCH_SIZE])
            for name, policy in policies.items():
                loss = cross_entropy(policy, y[i:i+BATCH_SIZE], args.training_mode, reduction="none")
                per_sequence.setdefault(name, []).append(loss.double())
        for name, values in per_sequence.items():
            values = torch.cat(values)
            levels.setdefault(name, {})[split] = values.mean().item()
            levels[name][split+"_se"] = values.std().item()/math.sqrt(len(values)) if len(values)>1 else 0.
    return levels, {name: len(pair[0]) for name, pair in datasets.items()}, hashes


def draw_panel(ax, run, split, levels, label="Model", color="#20252b"):
    positive = run["steps"] > 0
    ax.plot(run["steps"][positive], run["losses"][split][positive], color=color, lw=1.5, label=label, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Training step (log scale)")
    ax.set_ylabel("Cross-entropy (nats)")
    ax.grid(alpha=.18)
    ax.spines[["right", "top"]].set_visible(False)
    for i, (name, value) in enumerate(levels.items()):
        ax.axhline(value[split], color=COLORS.get(name, plt.get_cmap("tab20")(i)),
                   ls="--" if name.endswith("Mem") else ":", lw=1.25,
                   label=f"{name}: {value[split]:.4f}", alpha=.95)
    ax.axhline(math.log(run["args"]["C"]), color="#8e9398", lw=1., ls="-.", label="Uniform")
    ax.legend(fontsize=7.6, ncol=2, loc="best", framealpha=.88)


def save_plot(fig, path, title):
    fig.suptitle(title, fontsize=13)
    fig.text(.5, .012, NOTE, ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, .045, 1, .95))
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main(root=ROOT, p=None):
    torch.set_num_threads(THREADS)
    runs = load_runs(root)
    if p is not None:
        runs = [r for r in runs if r["args"]["p"] == p]
    if not runs:
        raise ValueError(f"No Markov runs found under {root}")
    cache = {}
    for run in runs:
        key = data_key(run)
        if key not in cache:
            a = run["args"]
            saved = run["path"] / "bayes_levels.csv"
            if saved.exists():
                with saved.open(newline="", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                levels = {row["algorithm"]: {k: float(row[k]) for k in
                          ("in_pool", "fresh_DT", "in_pool_se", "fresh_DT_se")} for row in rows}
                if len(levels) != 2*(a["p"]+1):
                    raise ValueError(f"Incomplete reference cache: {saved}")
                sizes = dict(in_pool=int(rows[0]["in_sequences"]), fresh_DT=int(rows[0]["ood_sequences"]))
                hashes = {k: run["config"][k] for k in ("task_pool_hash", "ood_hash")}
                cache[key] = levels, sizes, hashes
            else:
                print(f"Computing exact-dataset references: p={a['p']}, K={a['K']}", flush=True)
                cache[key] = reference_levels(run)
        levels, sizes, hashes = cache[key]
        for name, value in hashes.items():
            if run["config"].get(name) != value:
                raise ValueError(f"Dataset mismatch across runs: {run['path']}")
        run["levels"] = levels
        path = run["path"]
        with (path / "bayes_levels.csv").open("w", newline="", encoding="utf-8") as f:
            columns = ["algorithm", "in_pool", "fresh_DT", "in_pool_se", "fresh_DT_se", "in_sequences", "ood_sequences", "definition"]
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for name, values in levels.items():
                kind = ("count-smoothed" if name.endswith("Gen") else
                        "exact finite-pool Bayes" if name == f"{run['args']['p']+1}-Mem" else "projected likelihood")
                writer.writerow(dict(algorithm=name, **values, in_sequences=sizes["in_pool"],
                                     ood_sequences=sizes["fresh_DT"], definition=kind))
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        for ax, split, title in zip(axes, ("in_pool", "fresh_DT"), ("In-pool", "OOD (fresh tasks)")):
            draw_panel(ax, run, split, levels)
            ax.set_title(f"{title}; {sizes[split]} sequences")
        a = run["args"]
        save_plot(fig, path / "loss_curve.png", f"L={a['n_layers']}, p={a['p']}, K={a['K']}, N={a['sequence_length']}, seed={a['seed']}")
        print(f"Saved {path / 'loss_curve.png'}", flush=True)
    # 每个实验组目录：上排in，下排OOD，按K并排，便于对照论文图像。
    for parent in sorted({run["path"].parent for run in runs}):
        group = sorted([r for r in runs if r["path"].parent == parent], key=lambda r:r["args"]["K"])
        fig, axes = plt.subplots(2, len(group), figsize=(5*len(group), 8), squeeze=False)
        for j, run in enumerate(group):
            for i, split in enumerate(("in_pool", "fresh_DT")):
                draw_panel(axes[i,j], run, split, run["levels"])
                axes[i,j].set_title(f"{'In-pool' if i==0 else 'OOD'} | K={run['args']['K']}")
        a = group[0]["args"]
        save_plot(fig, parent / "loss_curves.png", f"L={a['n_layers']}, p={a['p']}: training dynamics and Bayes references")
    # 相同p/K叠加不同深度；核/评估数据的一致性已通过哈希检查。
    for p in sorted({r["args"]["p"] for r in runs}):
        group = [r for r in runs if r["args"]["p"] == p]
        Ks = sorted({r["args"]["K"] for r in group})
        fig, axes = plt.subplots(2, len(Ks), figsize=(5*len(Ks), 8), squeeze=False)
        for j, K in enumerate(Ks):
            pair = sorted([r for r in group if r["args"]["K"] == K], key=lambda r:r["args"]["n_layers"])
            if len({data_key(r) for r in pair}) != 1:
                raise ValueError("Depth comparison has inconsistent data settings")
            for i, split in enumerate(("in_pool", "fresh_DT")):
                ax = axes[i,j]
                first = pair[0]
                draw_panel(ax, first, split, first["levels"], label=f"L={first['args']['n_layers']}")
                for r in pair[1:]:
                    positive = r["steps"]>0
                    ax.plot(r["steps"][positive], r["losses"][split][positive], lw=1.5,
                            color="#bf2670", label=f"L={r['args']['n_layers']}", zorder=4)
                ax.set_title(f"{'In-pool' if i==0 else 'OOD'} | K={K}")
                ax.legend(fontsize=7.6, ncol=2, loc="best", framealpha=.88)
        save_plot(fig, root / f"p{p}_depth_comparison.png", f"Depth comparison, p={p}; matched task pools and evaluation data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--p", type=int, help="Only plot this Markov order")
    args = parser.parse_args()
    main(args.root, args.p)
