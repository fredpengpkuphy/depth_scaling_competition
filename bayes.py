"""Appendix III 的 p 阶扩展。r-point 包含预测 token，使用 r-1 个历史状态。

默认返回 1..p+1 的 Mem/Gen 参考族。只有完整阶 Mem 是原始
平稳生成模型的精确 Bayes；低阶 Mem 是投影似然，Gen 是计数平滑参考。
stationary_gen 提供完整阶 Gen 的平稳初态修正（Monte Carlo，而非闭式）。
数学定义及精确/近似边界见 readme.md。
"""
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F
from markov_tensor import stationary_context


@dataclass
class BayesConfig:
    alpha: float = 1.0               # 完整阶 Gen：真实 Dirichlet 行先验
    alpha_prime: float = 1.0         # 1-Gen：论文采用的近似先验
    chunk_size: int = 32             # 控制中间张量内存，不改变结果
    intermediate_alpha: float = 1.0  # 中间阶 Gen 的平滑参数，不声称是真实诱导先验
    task_chunk_size: int = 8         # 分块求平稳分布，避免高阶核的完整 double 副本


def _contexts(x, width, C):
    """截至每个位置的 width 元历史编码；短前缀在左侧补0，仅用作索引。"""
    if width == 0:
        return torch.zeros_like(x)
    powers = C ** torch.arange(width-1, -1, -1, device=x.device)
    return (F.pad(x, (width-1, 0)).unfold(1, width, 1) * powers).sum(-1)


class BayesPredictors:
    def __init__(self, task_pool, config=None, task_prior=None):
        self.config = config or BayesConfig()
        c = self.config
        if task_pool.ndim < 3 or task_pool.shape[0] < 1:
            raise ValueError("Expected (K,) + (C,)*(p+1), p>=1")
        self.K, self.C, self.p = task_pool.shape[0], task_pool.shape[-1], task_pool.ndim-2
        if self.C < 2 or any(size != self.C for size in task_pool.shape[1:]):
            raise ValueError("All state axes must have the same size C>=2")
        if not task_pool.is_floating_point() or not torch.isfinite(task_pool).all() or (task_pool <= 0).any():
            raise ValueError("Require finite strictly positive floating-point kernels, without BOS")
        if not torch.allclose(task_pool.sum(-1), torch.ones_like(task_pool.sum(-1)), atol=1e-6, rtol=1e-6):
            raise ValueError("Transition rows must sum to one")
        if not isinstance(c.chunk_size, int) or c.chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if any(not math.isfinite(a) or a <= 0 for a in (c.alpha, c.alpha_prime, c.intermediate_alpha)):
            raise ValueError("Dirichlet concentrations must be finite and positive")
        self.pool = task_pool
        if not isinstance(c.task_chunk_size, int) or c.task_chunk_size < 1:
            raise ValueError("task_chunk_size must be a positive integer")
        # 完整阶保留原始核；仅查询到的行转 double 并归一化。
        self.A = {self.p: task_pool.reshape(self.K, self.C**self.p, self.C)}
        self.mu = {q: torch.empty(self.K, self.C**q, device=task_pool.device,
                                 dtype=torch.float64) for q in range(self.p+1)}
        for q in range(self.p):
            self.A[q] = torch.empty(self.K, self.C**q, self.C, device=task_pool.device,
                                    dtype=torch.float64)
        for start in range(0, self.K, c.task_chunk_size):
            stop = min(start+c.task_chunk_size, self.K)
            T = task_pool[start:stop].double()
            T = T / T.sum(-1, keepdim=True)
            pi = stationary_context(T)
            joint = pi[..., None] * T.reshape(stop-start, self.C**self.p, self.C)
            for q in range(self.p+1):
                self.mu[q][start:stop] = pi.reshape(stop-start, self.C**(self.p-q), self.C**q).sum(1)
                if q < self.p:
                    marginal = joint.reshape(stop-start, self.C**(self.p-q), self.C**q, self.C).sum(1)
                    self.A[q][start:stop] = marginal / marginal.sum(-1, keepdim=True)
        self.pi = self.mu[self.p].to(task_pool.dtype)
        prior = (self.mu[0].new_ones(self.K) if task_prior is None
                 else torch.as_tensor(task_prior, device=task_pool.device, dtype=torch.float64))
        if prior.shape != (self.K,) or not torch.isfinite(prior).all() or (prior <= 0).any():
            raise ValueError("task_prior must have K finite positive weights")
        self.log_prior = (prior / prior.sum()).log()

    def _validate(self, x):
        if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1 or x.dtype != torch.long:
            raise ValueError("Expected nonempty int64 tokens (batch,length)")
        if x.device != self.pool.device or (x < 0).any() or (x >= self.C).any():
            raise ValueError("Tokens must match pool device and ordinary-state vocabulary; no BOS")

    @torch.no_grad()
    def predict(self, x, orders=None, return_posteriors=False, bos_token=False):
        """返回 {r-Gen/r-Mem: (B,N,C)}；p=1 默认仍为原来的四种。

        orders 默认 1..p+1；取 (1,p+1) 即一点/完整阶的四个参考。
        Mem 的 r 控制任务识别似然；识别后始终读取完整 p 阶核，不截断预测。
        Gen 的 r 控制计数窗口；历史不足 r-1 时约定输出均匀分布。
        return_posteriors=True 另返回 Mem 权重 (B,N,K)，可能占较多内存。
        bos_token=True：输入首位为C，前p个普通状态独立均匀；完整阶Gen为精确共轭预测。
        """
        # BOS启动：前p个普通状态独立均匀，初态不提供任务信息。
        if bos_token:
            if x.ndim != 2 or x.shape[1] < 2 or not (x[:, 0] == self.C).all():
                raise ValueError("Expected BOS at position 0 and at least one ordinary token")
            x = x[:, 1:]
        self._validate(x)
        orders = tuple(range(1, self.p+2)) if orders is None else tuple(sorted(set(orders)))
        if not orders or any(not isinstance(r, int) or not 1 <= r <= self.p+1 for r in orders):
            raise ValueError("orders must contain integers from 1 to p+1")
        B, N = x.shape
        C, p = self.C, self.p
        histories = {q: _contexts(x, q, C) for q in range(p+2)}
        log_transitions = {r: self.A[0].new_zeros(B, self.K) for r in orders}
        log_tables, initial = {}, {}
        for r in orders:
            q = r-1
            # 完整阶不缓存巨大的 log 核。
            if q < p:
                log_tables[r] = self.A[q].flatten(1).log().T
            initial[r] = (self.A[0].new_zeros(B, self.K) if q == 0 or bos_token else
                          self.mu[min(q, N)][:, histories[min(q, N)][:, min(q, N)-1]].T.log())
        output = {f"{r}-{kind}": [] for kind in ("Gen", "Mem") for r in orders}
        posteriors = {f"{r}-Mem": [] for r in orders}
        # 按已观察到的位置匹配历史，内存依赖 N² 而非 C**(p+1)。
        positions = torch.arange(N, device=x.device)
        tokens = F.one_hot(x, C).double()
        gen_policies = {}
        for r in orders:
            q = r-1
            previous = F.pad(histories[q][:, :-1], (1, 0))
            match = (histories[q][:, :, None] == previous[:, None, :])
            match &= (positions[None, :] <= positions[:, None]) & (positions[None, :] >= q)
            selected = match.double() @ tokens
            selected[:, :max(0, q-1)] = 0
            alpha = (self.config.alpha_prime if r == 1 else
                     self.config.alpha if r == p+1 else self.config.intermediate_alpha)
            gen = selected + alpha
            gen_policies[r] = (gen / gen.sum(-1, keepdim=True)).to(self.pool.dtype)
            if bos_token:
                gen_policies[r][:, :p-1] = 1/C
        for start in range(0, N, self.config.chunk_size):
            end = min(start+self.config.chunk_size, N)
            # 各 Mem 共用真正的任务条件预测；短前缀由平稳分布边缘化。
            rows = self.A[p].permute(1, 0, 2)[histories[p][:, start:end]].double()
            rows /= rows.sum(-1, keepdim=True)
            for t in range(start, min(end, p-1)):
                rows[:, t-start] = (1/C if bos_token else
                                    self.A[t+1].permute(1, 0, 2)[histories[t+1][:, t]])
            for r in orders:
                q = r-1
                events = histories[r][:, start:end]
                output[f"{r}-Gen"].append(gen_policies[r][:, start:end])
                if q == p:
                    event_rows = self.A[p].permute(1, 0, 2)[events // C].double()
                    event_log = (event_rows.gather(-1, (events % C)[..., None, None]
                                                  .expand(-1, -1, self.K, 1)).squeeze(-1).log()
                                 - event_rows.sum(-1).log())
                else:
                    event_log = log_tables[r][events]
                event_log[:, :max(0, min(end, p if bos_token else q)-start)] = 0
                transitions = log_transitions[r][:, None] + event_log.cumsum(1)
                likelihood = transitions + initial[r][:, None]
                # 未观测完整初始 q 元历史前，绝不能使用未来的 prefix 信息。
                for t in range(start, start if bos_token else min(end, q-1)):
                    likelihood[:, t-start] = self.mu[t+1][:, histories[t+1][:, t]].T.log()
                post = (likelihood + self.log_prior).softmax(-1)
                output[f"{r}-Mem"].append(torch.einsum("btk,btkc->btc", post, rows).to(self.pool.dtype))
                if return_posteriors:
                    posteriors[f"{r}-Mem"].append(post)
                log_transitions[r] = transitions[:, -1]
        result = {name: torch.cat(parts, 1) for name, parts in output.items()}
        if bos_token:
            uniform = self.pool.new_full((B, 1, C), 1/C)
            result = {name: torch.cat((uniform, policy), 1) for name, policy in result.items()}
        if return_posteriors:
            weights = {name: torch.cat(parts, 1) for name, parts in posteriors.items()}
            if bos_token:
                prior = self.log_prior.exp()[None, None].expand(B, 1, -1)
                weights = {name: torch.cat((prior, value), 1) for name, value in weights.items()}
            return result, weights
        return result

    @torch.no_grad()
    def stationary_gen(self, x, particles=512, seed=0, positions=None):
        """完整阶 Gen 的平稳初态修正：从 Dir(alpha+counts) 采样，再按初态加权。

        默认只计算末位置；positions 是0起始位置列表，可传 range(N) 计算AR。
        返回 policy、Monte Carlo standard_error、权重有效样本量 ess 和 positions。
        公式是精确积分，有限 particles 的数值结果有误差，需增加粒子核对收敛。
        此函数不使用训练池的具体矩阵；不支持低阶诱导后验的精确积分。
        """
        self._validate(x)
        if not isinstance(particles, int) or particles < 2:
            raise ValueError("particles must be an integer >=2")
        B, N = x.shape
        positions = [N-1] if positions is None else list(positions)
        if not positions or any(not isinstance(t, int) or not 0 <= t < N for t in positions):
            raise ValueError("positions must be nonempty valid zero-based indices")
        policy = self.A[0].new_empty(B, len(positions), self.C)
        error = torch.empty_like(policy)
        ess = self.A[0].new_empty(B, len(positions))
        C, p = self.C, self.p
        # Dirichlet.sample 使用全局 RNG，fork 后恢复全部 CPU/CUDA 随机流。
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            for i in range(B):
                for j, t in enumerate(positions):
                    seq = x[i:i+1, :t+1]
                    n = t+1
                    events = _contexts(seq, p+1, C)[0, p:]
                    counts = torch.bincount(events, minlength=C**(p+1)).reshape(C**p, C)
                    concentration = counts.double() + self.config.alpha
                    draws = torch.distributions.Dirichlet(concentration).sample((particles,))
                    pi = stationary_context(draws.reshape((particles,) + (C,)*(p+1)))
                    if n >= p:
                        history = _contexts(seq, p, C)[0]
                        weights = pi[:, history[p-1]]
                        prediction = draws[:, history[-1]]
                    else:
                        prefix = int(_contexts(seq, n, C)[0, -1])
                        mu = pi.reshape(particles, C**(p-n), C**n).sum(1)
                        joint = pi.reshape(particles, C**(p-n-1), C**n, C).sum(1)
                        weights = mu[:, prefix]
                        prediction = joint[:, prefix] / weights[:, None]
                    weights = weights / weights.sum()
                    mean = torch.einsum("s,sc->c", weights, prediction)
                    # 自归一化重要性采样的渐近标准误估计，不是严格置信界。
                    se = ((weights[:, None] * (prediction-mean)).square().sum(0)
                          * particles/(particles-1)).sqrt()
                    policy[i, j], error[i, j] = mean, se
                    ess[i, j] = 1 / weights.square().sum()
        return dict(policy=policy.to(self.pool.dtype), standard_error=error,
                    ess=ess, positions=positions)


def cross_entropy(policy, targets, training_mode="autoregressive", reduction="mean"):
    """自然对数（nats）；none 返回每条序列的平均/末位 loss。"""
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
    """D_KL(predictor || model)；池内/fresh 各求值再等权平均（IV2）。"""
    values = (torch.special.xlogy(policy, policy) - policy * model_logits.log_softmax(-1)).sum(-1)
    if training_mode == "autoregressive":
        return values.mean()
    if training_mode == "unautoregressive":
        return values[:, -1].mean()
    raise ValueError("Unknown training_mode")


def entropy_levels(task_pool):
    """r-Gen 大N条件熵极限 H(next|last r-1)，按任务平均；oracle 为完整阶。"""
    predictor = BayesPredictors(task_pool)
    result = {}
    for q in range(predictor.p+1):
        conditional_entropy = -torch.special.xlogy(predictor.A[q], predictor.A[q]).sum(-1)
        result[f"{q+1}-Gen_limit"] = (predictor.mu[q] * conditional_entropy).sum(-1).mean().item()
    result["oracle"] = result[f"{predictor.p+1}-Gen_limit"]
    return result
