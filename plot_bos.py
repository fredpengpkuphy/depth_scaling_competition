"""整理 BOS 注意力：训练曲线、位置分布、热图及与无BOS实验的loss对照。"""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_losses import load_runs, ROOT


# 绘图与统计设置；原始 CSV 不修改。
BASELINE_ROOT = ROOT
TAIL_FRACTION = .25                 # 后1/4位置，避免前部天然较大的BOS注意力干扰
ONSET_THRESHOLD = .1               # 描述性指标：最后一层tail均值首次达到此值的步数
LAYERS_PER_PAGE = 5                # 深层模型按页展示，避免10/20列热图过宽
DPI = 180
LAYER_COLORS = ("#2878b5", "#e58919", "#9361ad", "#159c9c", "#d74742")
SPLITS = ("in_pool", "fresh_DT")


def save(fig, path, title):
    path = path.parent / "figures" / path.name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(title)
    fig.savefig(path, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def style(ax, xlabel="Training step", ylabel="Attention to BOS"):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(alpha=.18)


def load_attention(run):
    a = run["args"]
    positions = np.arange(1, a["sequence_length"])
    columns = [f"pos_{p}" for p in positions]
    entries, keys = [], set()
    with (run["path"] / "bos_attention.csv").open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = (int(row["step"]), row["split"], int(row["layer"])-1, int(row["head"])-1)
            if key in keys:
                raise ValueError(f"Duplicate attention record: {run['path']}, {key}")
            keys.add(key)
            values = np.array([float(row[c]) for c in columns])
            if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
                raise ValueError(f"Invalid attention probabilities: {key}")
            if not np.isclose(values.mean(), float(row["mean"]), atol=1e-7, rtol=1e-6):
                raise ValueError(f"Recorded mean disagrees with position values: {key}")
            entries.append((key, values))
    steps = np.array(sorted({key[0] for key in keys}))
    indices = {step: i for i, step in enumerate(steps)}
    shape = (len(steps), a["n_layers"], a["n_heads"], len(positions))
    weights = {split: np.full(shape, np.nan) for split in SPLITS}
    for (step, split, layer, head), values in entries:
        weights[split][indices[step], layer, head] = values
    if any(not np.isfinite(w).all() for w in weights.values()):
        raise ValueError(f"Missing attention records: {run['path']}")
    if steps[-1] != run["steps"][-1] or not np.isin(steps, run["steps"]).all():
        raise ValueError(f"Attention/loss steps disagree: {run['path']}")
    return steps, positions, weights


def plot_run(run):
    steps, positions, weights = load_attention(run)
    a, path = run["args"], run["path"]
    tail = slice(len(positions)-max(1, int(np.ceil(len(positions)*TAIL_FRACTION))), None)
    uniform = 1/(positions+1)
    positive = steps > 0
    title = f"BOS attention | L={a['n_layers']}, p={a['p']}, K={a['K']}, seed={a['seed']}"
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), constrained_layout=True)
    summary, final = [], []
    run["bos_steps"], run["bos_tail"], run["tail_uniform"] = steps, {}, uniform[tail].mean()
    for i, split in enumerate(SPLITS):
        w = weights[split]
        mean, late = w.mean(-1), w[..., tail].mean(-1)
        run["bos_tail"][split] = late.mean(2)
        for layer in range(a["n_layers"]):
            color = plt.get_cmap("tab20")(layer % 20)
            if a["n_layers"] <= LAYERS_PER_PAGE:
                axes[i, 0].plot(steps[positive], mean.mean(2)[positive, layer], color=color, label=f"Layer {layer+1}")
                axes[i, 1].plot(steps[positive], late.mean(2)[positive, layer], color=color, label=f"Layer {layer+1}")
            axes[i, 2].plot(positions, w[-1, layer].mean(0), color=color, label=f"Layer {layer+1}")
        if a["n_layers"] > LAYERS_PER_PAGE:
            for j, values in enumerate((mean, late)):
                image = axes[i, j].pcolormesh(steps[positive], np.arange(1, a["n_layers"]+1),
                                            values.mean(2)[positive].T, shading="nearest", vmin=0, vmax=1, cmap="viridis")
                fig.colorbar(image, ax=axes[i, j], label="Attention to BOS")
        for j in (0, 1):
            axes[i, j].set_xscale("log")
        for j, reference in ((0, uniform.mean()), (1, uniform[tail].mean())):
            if a["n_layers"] <= LAYERS_PER_PAGE:
                axes[i, j].axhline(reference, ls=":", color="#777777", label="Uniform causal")
        axes[i, 2].plot(positions, uniform, ls=":", color="#777777", label="Uniform causal")
        for j, label in enumerate(("All non-BOS positions", f"Positions {positions[tail][0]}–{positions[-1]}", f"Position profile at step {steps[-1]}")):
            style(axes[i, j], "Query position (BOS=0)" if j == 2 else "Training step (log scale)")
            if j < 2 and a["n_layers"] > LAYERS_PER_PAGE:
                axes[i, j].set_ylabel("Layer")
            axes[i, j].set_title(f"{'In-pool' if i == 0 else 'OOD'} | {label}")
            if j == 2 or a["n_layers"] <= LAYERS_PER_PAGE:
                axes[i, j].legend(fontsize=7, ncol=2 if a["n_layers"]>5 else 1)
        for t, step in enumerate(steps):
            for layer in range(a["n_layers"]):
                for head in range(a["n_heads"]):
                    row = dict(step=int(step), split=split, layer=layer+1, head=head+1,
                               mean=mean[t, layer, head], tail_mean=late[t, layer, head],
                               last_position=w[t, layer, head, -1],
                               tail_uniform_ratio=late[t, layer, head]/uniform[tail].mean())
                    summary.append(row)
                    if t == len(steps)-1:
                        final.append(dict(run=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
                                          L=a["n_layers"], p=a["p"], K=a["K"], seed=a["seed"],
                                          loss=run["losses"][split][-1], **row))
    save(fig, path / "bos_attention.png", title + " | sequence/head means; raw curves")
    with (path / "bos_attention_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    for start in range(0, a["n_layers"], LAYERS_PER_PAGE):
        stop = min(start+LAYERS_PER_PAGE, a["n_layers"])
        fig, axes = plt.subplots(2, stop-start, figsize=(4*(stop-start), 6.5), squeeze=False, constrained_layout=True)
        for i, split in enumerate(SPLITS):
            for j, layer in enumerate(range(start, stop)):
                ax = axes[i, j]
                image = ax.pcolormesh(steps, positions, weights[split][:, layer].mean(1).T,
                                     shading="nearest", vmin=0, vmax=1, cmap="viridis", rasterized=True)
                ax.set(title=f"{'In-pool' if i == 0 else 'OOD'} | Layer {layer+1}",
                       xlabel="Training step", ylabel="Query position (BOS=0)")
        fig.colorbar(image, ax=axes.ravel().tolist(), label="Attention probability to BOS")
        suffix = f"_L{start+1}-{stop}" if a["n_layers"]>LAYERS_PER_PAGE else ""
        save(fig, path / f"bos_attention_heatmap{suffix}.png", title)
    print(f"Saved attention plots: {path}", flush=True)
    return final


def comparison_settings(run):
    keys = ("C", "p", "K", "sequence_length", "alpha", "d_model", "d_ff", "n_heads",
            "mlp_depth", "one_hot", "rope", "dropout", "training_mode", "lr", "batch_size",
            "data_seed", "eval_seed", "pool_size", "eval_in_sequences", "eval_ood_sequences",
            "weight_decay", "beta1", "beta2")
    return tuple(run["args"].get(k) for k in keys)


def validate_comparison(group):
    if len({comparison_settings(r) for r in group}) != 1:
        raise ValueError("Comparison has inconsistent controlled settings")
    for key in ("task_pool_hash", "ood_hash"):
        if len({r["config"].get(key) for r in group}) != 1:
            raise ValueError(f"Comparison has mismatched {key}")


def comparisons(root, runs, baselines):
    depths = sorted({r["args"]["n_layers"] for r in runs})
    colors = {L: plt.get_cmap("tab10")(i) for i, L in enumerate(depths)}
    ps = sorted({r["args"]["p"] for r in runs})
    Ks = sorted({r["args"]["K"] for r in runs})
    for seed in sorted({r["args"]["seed"] for r in runs}):
        seeded = [r for r in runs if r["args"]["seed"] == seed]
        seeded_ps = sorted({r["args"]["p"] for r in seeded})
        for p in seeded_ps:
            fig, axes = plt.subplots(2, len(Ks), figsize=(5*len(Ks), 8), squeeze=False, constrained_layout=True)
            for j, K in enumerate(Ks):
                group = sorted([r for r in seeded if (r["args"]["p"], r["args"]["K"]) == (p,K)], key=lambda r:r["args"]["n_layers"])
                if not group: continue
                validate_comparison(group)
                for r in group:
                    L = r["args"]["n_layers"]
                    matches = [b for b in baselines if (b["args"]["p"], b["args"]["K"], b["args"]["n_layers"], b["args"]["seed"]) == (p,K,L,seed)]
                    if len(matches)>1: raise ValueError("Ambiguous no-BOS baseline")
                    baseline = matches[0] if matches else None
                    if baseline:
                        if comparison_settings(r) != comparison_settings(baseline) or r["config"]["task_pool_hash"] != baseline["config"]["task_pool_hash"]:
                            raise ValueError("Unmatched no-BOS baseline")
                        r["baseline"] = baseline
                    for i, split in enumerate(SPLITS):
                        ax = axes[i,j]
                        for data,label,ls in ((r,f"L={L}, BOS","-"),(baseline,f"L={L}, no BOS","--")):
                            if data:
                                mask = data["steps"]>0
                                ax.plot(data["steps"][mask],data["losses"][split][mask],color=colors[L],ls=ls,lw=1.25,label=label)
                        ax.set_xscale("log");style(ax,"Training step (log scale)","Cross-entropy (nats)")
                        ax.set_title(f"{split} | K={K}");ax.legend(fontsize=7.5,ncol=2)
            save(fig,root/f"bos_loss_comparison_p{p}_seed{seed}.png",f"p={p}, seed={seed} | Same task pools/settings; BOS changes initial law and vocabulary")
        fig,axes=plt.subplots(len(seeded_ps),len(Ks),figsize=(5*len(Ks),3.5*len(seeded_ps)),squeeze=False,constrained_layout=True)
        for i,p in enumerate(seeded_ps):
            for j,K in enumerate(Ks):
                ax=axes[i,j];group=[r for r in seeded if (r["args"]["p"],r["args"]["K"])==(p,K)]
                if not group:continue
                for r in sorted(group,key=lambda r:r["args"]["n_layers"]):
                    L=r["args"]["n_layers"];mask=r["bos_steps"]>0
                    for split,ls,name in (("in_pool","-","in"),("fresh_DT","--","OOD")):
                        ax.plot(r["bos_steps"][mask],r["bos_tail"][split][mask,-1],ls=ls,color=colors[L],label=f"L={L}, {name}")
                ax.axhline(group[0]["tail_uniform"],ls=":",color="gray",label="Uniform causal")
                ax.set_xscale("log");style(ax,"Training step (log scale)");ax.set_title(f"p={p}, K={K}");ax.legend(fontsize=7,ncol=2)
        save(fig,root/f"bos_attention_overview_seed{seed}.png",f"seed={seed} | Last-layer BOS attention, mean over last quarter of positions")
    for L,p in sorted({(r["args"]["n_layers"],r["args"]["p"]) for r in runs}):
        group=[r for r in runs if (r["args"]["n_layers"],r["args"]["p"])==(L,p)]
        seeds=sorted({r["args"]["seed"] for r in group})
        if len(seeds)<2:continue
        for attention in (False,True):
            fig,axes=plt.subplots(2,len(Ks),figsize=(5*len(Ks),7),squeeze=False,constrained_layout=True)
            for j,K in enumerate(Ks):
                pair=sorted([r for r in group if r["args"]["K"]==K],key=lambda r:r["args"]["seed"])
                if not pair:continue
                validate_comparison(pair)
                for r in pair:
                    for i,split in enumerate(SPLITS):
                        steps=r["bos_steps"] if attention else r["steps"];mask=steps>0
                        values=r["bos_tail"][split][:,-1] if attention else r["losses"][split]
                        axes[i,j].plot(steps[mask],values[mask],label=f"seed={r['args']['seed']}")
                        axes[i,j].set_xscale("log");style(axes[i,j],"Training step (log scale)","Last-layer attention to BOS" if attention else "Cross-entropy (nats)")
                        axes[i,j].set_title(f"{split} | K={K}");axes[i,j].legend(fontsize=8)
            kind="attention" if attention else "loss"
            save(fig,root/f"bos_{kind}_seed_comparison_L{L}_p{p}.png",f"L={L}, p={p} | Matched task pools/evaluation data, different model/training seeds")


def cached_attention(run):
    path=run["path"]/"bos_attention_summary.csv"
    layers = run["args"]["n_layers"]
    required = ["bos_attention.png"]
    if layers <= LAYERS_PER_PAGE:
        required.append("bos_attention_heatmap.png")
    else:
        required.extend(f"bos_attention_heatmap_L{i+1}-{min(i+LAYERS_PER_PAGE,layers)}.png"
                        for i in range(0,layers,LAYERS_PER_PAGE))
    if any(not (run["path"]/"figures"/name).exists() for name in required):
        return None
    if not path.exists() or path.stat().st_mtime<max((run["path"]/"bos_attention.csv").stat().st_mtime,(run["path"]/"loss.csv").stat().st_mtime):
        return None
    with path.open(newline="",encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
    a=run["args"];steps=np.array(sorted({int(r["step"]) for r in rows}));idx={s:i for i,s in enumerate(steps)}
    shape=(len(steps),a["n_layers"],a["n_heads"])
    tail={s:np.full(shape,np.nan) for s in SPLITS};final=[]
    for row in rows:
        s,l,h=int(row["step"]),int(row["layer"]),int(row["head"])
        tail[row["split"]][idx[s],l-1,h-1]=float(row["tail_mean"])
        if s==steps[-1]:
            values={k:float(row[k]) for k in ("mean","tail_mean","last_position","tail_uniform_ratio")}
            final.append(dict(run=str(run["path"]),L=a["n_layers"],p=a["p"],K=a["K"],seed=a["seed"],loss=run["losses"][row["split"]][-1],step=s,split=row["split"],layer=l,head=h,**values))
    if any(not np.isfinite(v).all() for v in tail.values()):raise ValueError("Incomplete cached attention summary")
    positions=np.arange(1,a["sequence_length"]);count=max(1,int(np.ceil(len(positions)*TAIL_FRACTION)))
    run["bos_steps"],run["bos_tail"],run["tail_uniform"]=steps,{s:v.mean(2) for s,v in tail.items()},(1/(positions+1))[-count:].mean()
    print(f"Reused attention summary: {run['path']}",flush=True)
    return final

def main(root=ROOT, baseline_root=BASELINE_ROOT):
    runs = [r for r in load_runs(root) if r["args"].get("bos_token")]
    if not runs:
        raise ValueError(f"No BOS runs under {root}")
    final = [row for r in runs for row in (cached_attention(r) or plot_run(r))]
    comparisons(root, runs, [r for r in load_runs(baseline_root) if not r["args"].get("bos_token")])
    names = {(r["args"]["n_layers"], r["args"]["p"], r["args"]["K"], r["args"]["seed"]): r["path"].relative_to(root).as_posix() for r in runs}
    for row in final:
        row["run"] = names[(row["L"], row["p"], row["K"], row["seed"])]
    with (root / "bos_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(final[0])); writer.writeheader(); writer.writerows(final)
    print("Saved BOS overview and summary", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--baseline-root", type=Path, default=BASELINE_ROOT)
    args = parser.parse_args()
    main(args.root.resolve(), args.baseline_root.resolve())
