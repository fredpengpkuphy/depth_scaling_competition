"""Online stationary sequences from a frozen K-task pool or fresh draws from D_T."""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from markov_tensor import sample_transition_tensor, stationary_context, sample_sequences


@dataclass
class DataConfig:
    """数据默认超参；训练时可在 train.py 顶部覆盖。"""
    C: int = 10               # 状态数
    p: int = 1                # 依赖前 p 个状态
    alpha: float = 1.0        # 对称 Dirichlet 每个分量的浓度
    K: int | None = 8         # 固定核数；None/inf 表示每条序列新抽核
    sequence_length: int = 256  # N 个预测位置，生成 N+1 个状态
    batch_size: int = 128
    device: str = "cpu"
    bos_token: bool = False   # BOS 编号为 C；首位 BOS，首个普通状态均匀抽取


class MarkovSampler:
    def __init__(self, config: DataConfig, task_pool=None):
        self.config = config
        self.pool = self.stationary = None
        if config.sequence_length < 1 or config.batch_size < 1:
            raise ValueError("sequence_length and batch_size must be positive")
        if config.K is not None and not math.isinf(config.K):
            if not isinstance(config.K, int) or config.K < 1:
                raise ValueError("K must be a positive integer, None, or infinity")
            shape = (config.K,) + (config.C,) * (config.p + 1)
            if task_pool is not None and tuple(task_pool[:config.K].shape) != shape:
                raise ValueError("Shared task pool shape does not match data configuration")
            self.pool = (self.draw_kernels(config.K) if task_pool is None
                         else task_pool[:config.K].to(config.device))
            self.stationary = stationary_context(self.pool)

    def draw_kernels(self, count):
        c = self.config
        return sample_transition_tensor(c.C, c.p, c.alpha, count, c.device)

    @torch.no_grad()
    def get_batch(self, batch_size=None, sequence_length=None, fresh=False, return_tasks=False):
        """fresh=True evaluates generalization on new independent D_T kernels.

        Task ids are -1 for fresh kernels; no task id is supplied to the transformer.
        """
        c = self.config
        B = c.batch_size if batch_size is None else batch_size
        N = c.sequence_length if sequence_length is None else sequence_length
        if B < 1 or N < 1:
            raise ValueError("batch size and sequence length must be positive")
        if fresh or self.pool is None:
            T = self.draw_kernels(B)
            pi = stationary_context(T)
            ids = torch.full((B,), -1, device=c.device, dtype=torch.long)
        else:
            ids = torch.randint(len(self.pool), (B,), device=c.device)
            T, pi = self.pool[ids], self.stationary[ids]
        if c.bos_token:
            # 从均匀历史启动，而非平稳启动；p=1 时严格对应 BOS 转移行。
            uniform = torch.full_like(pi, 1 / pi.shape[-1])
            states = sample_sequences(T, N, uniform)
            bos = torch.full((B, 1), c.C, device=c.device, dtype=torch.long)
            seq = torch.cat((bos, states), dim=1)
        else:
            seq = sample_sequences(T, N + 1, pi)
        result = (seq[:, :-1].contiguous(), seq[:, 1:].contiguous())
        return (*result, ids) if return_tasks else result
