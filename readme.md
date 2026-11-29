# Markov 数据与 Transformer

依据 `2604.12151v1.pdf` 主实验及作者代码，非 SA-transformer。依赖 Python ≥3.9、PyTorch ≥2.0；验证画图另需 matplotlib。

## 文件与调参

- `markov_chain.py`：一阶核、平稳分布；`T[current,next]` 是论文列随机记法的转置。
- `markov_tensor.py`：p 阶扩展，p 个历史轴（从旧到新）加一个下一状态轴；空间随 `C**p` 增长。
- `data_sample.py`：固定 K 个核或 `K=None`/`inf` 时逐序列从 D_T 抽新核；返回错位的 `(x,y)`，形状均为 `(B,N)`。
- `model.py`：可调宽度/层数/头数/MLP 深度的因果 Transformer。
- `train.py`：超参集中在开头的 `DATA`、`MODEL`、`TrainConfig`，命令行可覆盖。
- `run_experiments.sh`：单 GPU、单 seed、多 K 顺序训练；重复执行时自动从 `latest.pt` 续训。
- `bayes.py`、`check_bayes.py`：四种参考 policy、CE/KL，以及参考 level 的数值验证。
- `linear_regression.py`、`model_regression.py`、`train_regression.py`：固定有限输入/任务池的向量回归 ICL，见下文。

## 主实验

默认 C=10、p=1、alpha=1、N=256、batch=128；可学习 embedding，D=64、2层单头、RoPE、MLP隐藏宽度256/GELU、无bias/dropout、LN无可学习参数。残差投影初始化方差 `1/(2LD)`，其余 `1/D`。最终 LN 与作者代码一致，论文输出公式未显式写出。

AdamW：lr=0.001、betas=(0.9,0.95)，仅矩阵参数使用 weight decay=0.001，无学习率调度，默认100万步。

**控制变量**：每组均用相同 `data_seed` 和相同 `pool_size=1024` 抽取母池，再取前 K 个；只改变 K。模型初始化与训练采样种子固定。评估使用独立 `eval_seed`：先生成同一批 OOD，再生成池内数据，整个训练期间重复使用。无需额外共享数据文件。`config.json` 记录配置及母池子集、初始权重、OOD 输入的哈希，方便核对。

池内评估默认 **8K条**、OOD **2048条**（按论文；作者示例的 OOD 128条偏小）。序列在 CPU 生成并固定，每次分批传入 GPU；不反传、不改变训练随机流。每10步评估并保存CSV，无对数间隔。

在 **Git Bash** 中运行（脚本会自动切换到本目录）：

```bash
bash run_experiments.sh
# 默认 Figure 2a：K=8、128、1024，seed=0，每组100万步。

KS="8 16 32 64 128 256 512 1024" ROOT="runs/full_seed0" bash run_experiments.sh
# 完整 K 扫描。日常修改其他超参请编辑 train.py 开头，并使用新 ROOT。
```

`PYTHON` 默认指向本机 miniconda；换环境时在脚本开头修改，或用环境变量覆盖。单独训练示例：`python train.py --K 128 --output runs/K128`。默认不保存任何checkpoint；需要时设置 `TrainConfig.save_checkpoints=True` 或加 `--save-checkpoints`，每1000步保存历史模型，同时更新 `latest.pt`；结束时也更新latest。存在latest时可加 `--resume`。输出目录非空时禁止直接覆盖。

```text
runs/paper_seed0/
  K8.log、K128.log、K1024.log       # 终端日志
  K8/                             # 每个 K 独立目录
    config.json                   # 配置与控制变量核对信息
    loss.csv                      # step, train_ce, in_pool, fresh_DT, elapsed_seconds
    latest.pt                     # 仅开启checkpoint保存时生成，用于续训
    checkpoints/step_*.pt          # 仅开启保存时，每1000步一份模型
    completed.json                # 完成标记
```

CSV 的 `train_ce` 是更新前当前 batch 的 loss，`in_pool/fresh_DT` 是更新后的固定评估集 loss；step=0 没有训练 batch，故该列为空。记录步数为0、10、20……及最终步。最新 checkpoint 后因中断而多出的 CSV 记录，会在续训时移除再重算。未保存checkpoint的实验无法断点续训。

终端默认每100步仅显示 `Step ... | in: ... | ood: ...`，另显示初始/结束状态。

**本机测速**：RTX 4060 Laptop 8GB，PyTorch 2.6.0+cu124；默认 FP32，4个 CPU 线程，含在线数据生成和反传。GPU约29毫秒/训练步，CPU约142毫秒/步，GPU约快5倍。GPU训练峰值分配约316 MiB、保留约386 MiB。此速度不包含频繁评估；现在每10步评估一次，实际总时间会增加，尤其K大时。CPU同样可运行：`DEVICE=cpu bash run_experiments.sh`。

## 扩展选项

- `--one-hot`：固定 one-hot 补零至 D，无 embedding 矩阵，要求 D≥词表大小。
- `--bos-token`：普通状态仍为 C，BOS编号为C；序列 `[BOS,s1,...,sN]`，s1均匀，后续按原核转移，不再出现BOS；N包含BOS输入位置。p>1时前p个普通状态独立均匀。训练数据到BOS概率为零，模型输出不硬编码。
- `--training-mode unautoregressive`：固定长度，只计算最后位置的下一状态CE；因果mask不变。AR默认平均所有位置。固定长度N=1024需显式 `--sequence-length 1024`。

主实验请保持 p=1、关闭BOS/one-hot、使用 autoregressive。

## 四种算法参考

`BayesPredictors(pool).predict(x)` 返回四种 `(B,N,C)` policy，适用于一阶、无BOS、平稳初始化：

| 算法 | 解析式（Appendix III） |
|---|---|
| 1-Gen | `(状态计数+alpha_prime)/(n+C*alpha_prime)`，alpha_prime=1为论文采用的近似先验 |
| 2-Gen | 当前状态对应行的 `(转移计数+alpha)/(该行总计数+C*alpha)` |
| 1-Mem | `w_k ∝ ∏ pi_k[s_i]`；输出 `Σ w_k T_k[s_n,:]` |
| 2-Mem | `w_k ∝ pi_k[s1] ∏ T_k[s_(i-1),s_i]`；同上输出后验加权转移行 |

`cross_entropy(policy,y,training_mode=...)` 使用自然对数（nats）；`entropy_levels(pool)` 返回大N极限。`policy_kl(policy,model_logits)` 可用于 IV2：池内和OOD分别计算，再等权平均，不能只靠单个loss判断phase。

`python check_bayes.py` 验证Figure A1，`python check_bayes.py --ood` 测OOD；结果分别生成到 `results/bayes/` 和其 `ood/` 子目录。默认8个任务集合、每设置1024条序列，超参在文件开头。

已通过短序列手算、与作者四个estimator的逐policy比较。K=128、N=256、C=10、alpha=1的AR参考loss：

| 算法 | 池内 | OOD |
|---|---:|---:|
| 1-Gen | 2.3010 | 2.3014 |
| 2-Gen | 2.1215 | 2.1234 |
| 1-Mem | 2.1490 | 2.3835 |
| 2-Mem | 1.9440 | 2.4838 |

与Figure A1/2a的图上近似读数一致，非作者原始数值逐点复现。模型与作者同权重对照：参数均为91,392，前向和梯度一致至浮点误差；不同seed轨迹不要求逐步一致。已检查多K的初始模型/OOD一致、任务池嵌套，以及短训练中CUDA中断续训的逐权重一致性。

## 向量线性回归 ICL

仅参考 `Emergent inverse depth scaling from nonlinearity in attention.pdf` 的公式(1)–(4)，去掉旋转 O，标签扩展为 `y=B.T @ x`，x/y 均为 d 维、B 为 d×d。模型继续使用现有的 attention/MLP blocks，不使用该论文的双 stream 架构。

超参在 `train_regression.py` 开头：

- `DATA`：默认 d=32、C=1000 个固定 x、K=128 个固定 B、N=64 个有标签 context、q=1 个 query。每个序列选一个 B，再从 x 池无放回抽 N+q 个不同输入，要求 N+q≤C。
- `lambda_j=x_scale*j**(-a)`；B 的每列独立，协方差 `omega_j=beta_scale/d*j**(-b)`。默认 a=b=0、x_scale=beta_scale=1，因此每个输出分量的总体方差为1；改变指数后不额外归一化。`x_seed`、`beta_seed` 是独立随机流，训练池在启动时生成并固定。
- `MODEL`：默认宽度64、两层单头、MLP宽度256。d/q 统一取 DATA 的值。输入 `[x,y]` 经一个 `2d→D` 线性层进入同一个 residual stream，最后由 `D→d` 输出 query 预测。
- context 之间**双向可见并逐层更新**，context 不能看 query；各 query 只能看全部 context 和自身，彼此不可见。query 的输入标签始终为0，真实标签只进入 loss。
- 只对最后 q 个 query 计算标准 MSE，平均 batch×q×d，不使用 autoregressive loss、Markov 转移或 BOS。
- `TRAIN`：优化器沿用主实验；每10步写 CSV、每100步打印 in/OOD MSE；默认不保存checkpoint。OOD固定同一个 x 池，只换独立新 B，并在整个训练期间重复使用固定评估数据。`eval_seed` 应与 `beta_seed` 不同。

在本目录的 PowerShell 中执行：

```powershell
& "C:\Users\11402\miniconda3\python.exe" .\train_regression.py --steps 100000 --output runs/regression_K128
# 可通过 --a 1 --b 0.5 --q 4 --n-layers 4 等修改配置。
```

每个实验保存 `config.json`、`loss.csv`、`completed.json`；CSV列为 `step,train_mse,in_pool,fresh_B,elapsed_seconds`。需要checkpoint时加 `--save-checkpoints`，每1000步保存；续训加 `--resume`。固定池可按保存的配置和种子重新生成。不同配置使用新输出目录。
