# 文件功能

- `markov_chain.py`：一阶 Markov 转移矩阵及平稳分布。
- `markov_tensor.py`：p 阶 Markov 转移张量、平稳分布及序列生成。
- `data_sample.py`：从固定 K 个任务或新 Dirichlet 任务采样训练数据，支持 BOS。
- `model.py`：可调层数、宽度和头数的因果 Transformer，支持 BOS 注意力监测。
- `train.py`：Markov 训练及 in/OOD loss 评估，保存 loss 和 BOS 注意力 CSV。
- `run_experiments.sh`：按顺序运行多个 K 的训练实验。
- `bayes.py`：计算 p 阶任务的各阶 Mem/Gen policy 和参考 loss。
- `check_bayes.py`：数值评估 Mem/Gen 的 in/OOD 参考水平。
- `plot_losses.py`：绘制 loss 曲线和 Bayes 参考线，图片保存在对应的 `figures` 子目录。
- `plot_bos.py`：绘制 BOS 注意力曲线、位置分布和热图，汇总统计并对照无BOS实验。
- `linear_regression.py`：固定 x/B 任务池的向量线性回归数据及标签生成。
- `model_regression.py`：接收 x/label 拼接输入、输出向量预测的 Transformer。
- `train_regression.py`：回归任务训练及 in/OOD MSE 评估。
- `experiments.xlsx`：实验记录表。

# 启动训练（PowerShell）

```powershell
Set-Location "C:\Users\11402\Desktop\北大\大三上\刘子鸣老师\codes\data_and_model"
$python = "C:\Users\11402\miniconda3\python.exe"

# Markov：p=2、L=2，依次运行 K=8、128、1024，各10万步
foreach ($k in 8,128,1024) {
    & $python .\train.py --p 2 --n-layers 2 --K $k --seed 1 --steps 100000 --output "runs/no_BOS_L2_p2_seed1/K$k"
}

# BOS 示例：自动记录各层注意力
& $python .\train.py --bos-token --p 1 --n-layers 2 --K 8 --seed 2 --steps 100000 --output runs/BOS_L2_p1_seed2/K8

# 线性回归
& $python .\train_regression.py --K 128 --n-layers 2 --steps 100000 --output runs/regression_new/K128

# 使用 Bash 脚本批量运行（参数默认取脚本及 train.py 开头配置）
& "D:\Git\bin\bash.exe" ./run_experiments.sh
```

超参集中在各文件开头，也可通过命令行覆盖；每次新实验使用新的输出目录，默认不保存 checkpoint。

实验统一放在 `runs/BOS_L{L}_p{p}_seed{seed}/K{K}` 或 `runs/no_BOS_L{L}_p{p}_seed{seed}/K{K}`，图片放在所属目录的 `figures` 中。
