"""Paper's first-order Dirichlet Markov ensemble (row-stochastic convention)."""
import torch
from markov_tensor import sample_transition_tensor, stationary_context, sample_sequences

# 一阶核默认值；训练参数统一在 train.py 顶部调整。
C = 10
ALPHA = 1.0
COUNT = 1
DEVICE = "cpu"
BOS_TOKEN = False


def sample_transition_matrix(C=C, alpha=ALPHA, count=COUNT, device=DEVICE,
                             bos_token=BOS_TOKEN):
    """Return (count,C,C); T[current,next] = P(next|current).

    This is the transpose of the paper's column-stochastic notation.
    """
    T = sample_transition_tensor(C=C, p=1, alpha=alpha, count=count, device=device)
    if not bos_token:
        return T
    # 末行 BOS -> 普通状态均匀；末列所有状态 -> BOS 均为零。
    extended = torch.zeros(count, C + 1, C + 1, device=device, dtype=T.dtype)
    extended[:, :C, :C] = T
    extended[:, C, :C] = 1 / C
    return extended


def stationary_distribution(T):
    """Accept a single (C,C) matrix or a batch (K,C,C)."""
    return stationary_context(T.unsqueeze(0))[0] if T.ndim == 2 else stationary_context(T)


__all__ = ["sample_transition_matrix", "stationary_distribution", "sample_sequences"]
