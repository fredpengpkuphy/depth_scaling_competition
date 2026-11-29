"""论文 Appendix III 的四种 predictor；一阶、无 BOS、平稳初始分布。"""
from dataclasses import dataclass
import torch
from torch.nn import functional as F
from markov_chain import stationary_distribution


@dataclass
class BayesConfig:
    alpha: float = 1.0        # 2-Gen：转移行的 Dirichlet 浓度
    alpha_prime: float = 1.0  # 1-Gen：论文对平稳分布采用的近似先验
    chunk_size: int = 32      # 控制中间张量内存，不改变预测结果


class BayesPredictors:
    def __init__(self, task_pool, config=None):
        self.config = config or BayesConfig()
        if task_pool.ndim != 3 or task_pool.shape[1] != task_pool.shape[2]:
            raise ValueError("Require first-order task_pool (K,C,C), without BOS")
        if (task_pool <= 0).any():
            raise ValueError("Require strictly positive Dirichlet kernels, without BOS")
        if min(self.config.alpha, self.config.alpha_prime, self.config.chunk_size) <= 0:
            raise ValueError("Concentrations and chunk_size must be positive")
        self.pool = task_pool
        self.pi = stationary_distribution(task_pool)

    @torch.no_grad()
    def predict(self, x):
        """返回 {算法: (B,N,C) policy}；每个位置只使用截至该位置的输入。

        Mem 后验使用均匀任务先验，log-space 累积并以 softmax 归一化。
        2-Gen 严格采用 III10 的计数公式（不额外拟合初始平稳分布因子）。
        """
        c = self.config
        B, N = x.shape
        K, C, _ = self.pool.shape
        if N < 1 or (x < 0).any() or (x >= C).any():
            raise ValueError("Require nonempty ordinary-state sequences, without BOS")
        counts = self.pool.new_zeros(B, C)
        pairs = self.pool.new_zeros(B, C*C)
        log1 = self.pool.new_zeros(B, K)
        log2 = self.pi[:, x[:, 0]].T.log()
        output = {name: [] for name in ("1-Gen", "2-Gen", "1-Mem", "2-Mem")}
        for start in range(0, N, c.chunk_size):
            end = min(start + c.chunk_size, N)
            tokens = x[:, start:end]
            uni = F.one_hot(tokens, C).to(self.pool.dtype)
            cumulative = uni.cumsum(1) + counts[:, None]
            one_gen = cumulative + c.alpha_prime
            output["1-Gen"].append(one_gen / one_gen.sum(-1, keepdim=True))
            increments = self.pool.new_zeros(B, end-start, C*C)
            first = max(1, start)
            if first < end:
                indices = x[:, first-1:end-1] * C + x[:, first:end]
                increments[:, first-start:] = F.one_hot(indices, C*C).to(self.pool.dtype)
            cumulative_pairs = increments.cumsum(1) + pairs[:, None]
            rows = cumulative_pairs.reshape(B, end-start, C, C).gather(
                2, tokens[:, :, None, None].expand(-1, -1, 1, C)).squeeze(2)
            two_gen = rows + c.alpha
            output["2-Gen"].append(two_gen / two_gen.sum(-1, keepdim=True))
            likelihood1 = log1[:, None] + (uni @ self.pi.log().T).cumsum(1)
            likelihood2 = log2[:, None] + (increments @ self.pool.log().flatten(1).T).cumsum(1)
            # 每个候选核读取当前状态对应的转移行，而非输出平稳分布。
            transition_rows = self.pool.permute(1, 0, 2)[tokens]
            for name, likelihood in (("1-Mem", likelihood1), ("2-Mem", likelihood2)):
                output[name].append(torch.einsum(
                    "btk,btkc->btc", likelihood.softmax(-1), transition_rows))
            counts, pairs = cumulative[:, -1], cumulative_pairs[:, -1]
            log1, log2 = likelihood1[:, -1], likelihood2[:, -1]
        return {name: torch.cat(parts, 1) for name, parts in output.items()}


def cross_entropy(policy, targets, training_mode="autoregressive", reduction="mean"):
    """自然对数，单位 nats；none 返回每条序列的平均/末位 loss。"""
    values = -policy.gather(-1, targets[..., None]).squeeze(-1).log()
    if training_mode == "autoregressive":
        values = values.mean(1)
    elif training_mode == "unautoregressive":
        values = values[:, -1]
    else:
        raise ValueError("Unknown training_mode")
    if reduction not in ("mean", "none"):
        raise ValueError("reduction must be mean or none")
    return values.mean() if reduction == "mean" else values


def policy_kl(policy, model_logits, training_mode="autoregressive"):
    """D_KL(predictor || model)；分别对池内和 fresh 数据求值后取 1/2 平均（IV2）。"""
    values = (torch.special.xlogy(policy, policy) - policy * model_logits.log_softmax(-1)).sum(-1)
    if training_mode == "autoregressive":
        return values.mean()
    if training_mode == "unautoregressive":
        return values[:, -1].mean()
    raise ValueError("Unknown training_mode")


def entropy_levels(task_pool):
    """III9/III11：平稳分布熵与 oracle 转移条件熵；按任务平均。"""
    pi = stationary_distribution(task_pool)
    one = -torch.special.xlogy(pi, pi).sum(-1)
    two = -(pi * torch.special.xlogy(task_pool, task_pool).sum(-1)).sum(-1)
    return {"1-Gen_limit": one.mean().item(), "oracle": two.mean().item()}
