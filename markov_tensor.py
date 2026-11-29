"""Order-p Markov kernels: T[s_(t-p+1), ..., s_t, s_(t+1)]."""
import torch

# 默认核参数；训练时由 train.py 顶部配置覆盖。
C = 10                 # 状态数
P = 1                  # 历史阶数
ALPHA = 1.0            # 每个 Dirichlet 分量的浓度
COUNT = 1              # 一次抽取的核数
DEVICE = "cpu"
STATIONARY_TOL = 1e-10  # 平稳分布迭代误差
MAX_ITER = 100_000
PROB_TOL = 1e-6        # 概率归一化校验误差


def sample_transition_tensor(C=C, p=P, alpha=ALPHA, count=COUNT, device=DEVICE):
    """Independent Dirichlet(alpha,...,alpha) for every history; shape (K,C,...,C)."""
    if C < 2 or p < 1 or count < 1 or alpha <= 0:
        raise ValueError("Require C>=2, p>=1, count>=1 and alpha>0")
    concentration = torch.full((C,), float(alpha), device=device)
    return torch.distributions.Dirichlet(concentration).sample((count,) + (C,) * p)


@torch.no_grad()
def stationary_context(T, tol=STATIONARY_TOL, max_iter=MAX_ITER):
    """Stationary law over C**p histories, without constructing a dense C**p square matrix.

    Cost/memory grow exponentially with p. Raise on nonconvergence rather than
    silently substituting a burn-in approximation. T includes a leading batch axis.
    """
    C, p = T.shape[-1], T.ndim - 2
    if p < 1 or any(n != C for n in T.shape[1:]):
        raise ValueError("Expected shape (batch,) + (C,)*(p+1)")
    if not torch.isfinite(T).all() or (T < 0).any() or not torch.allclose(
        T.sum(-1), torch.ones_like(T.sum(-1)), atol=PROB_TOL, rtol=PROB_TOL
    ):
        raise ValueError("Transition rows must be finite nonnegative probability vectors")
    weights = T.double().reshape(T.shape[0], C**p, C)
    weights = weights / weights.sum(-1, keepdim=True)
    if p == 1:
        eye = torch.eye(C, device=T.device, dtype=torch.float64)
        A = eye - weights.transpose(-1, -2) + torch.ones_like(weights)
        pi = torch.linalg.solve(A, torch.ones(T.shape[0], C, 1, device=T.device,
                                             dtype=torch.float64)).squeeze(-1)
    else:
        pi = torch.full((T.shape[0], C**p), 1 / C**p, device=T.device, dtype=torch.float64)
        for _ in range(max_iter):
            # Sum over oldest state, retain suffix and append next state.
            new = (pi.unsqueeze(-1) * weights).reshape(T.shape[0], C, C**p).sum(1)
            if (new - pi).abs().amax() < tol:
                pi = new
                break
            pi = new
        else:
            raise RuntimeError("Stationary context distribution did not converge")
    pi = pi.clamp_min(0)
    return (pi / pi.sum(-1, keepdim=True)).to(T.dtype)


@torch.no_grad()
def sample_sequences(T, length, initial=None):
    """One sequence per kernel, stationary initialization; return (batch,length) int64.

    initial optionally supplies the stationary context probabilities (batch,C**p).
    Even a sequence shorter than p is the prefix of a stationary history.
    """
    if length < 1:
        raise ValueError("length must be positive")
    C, p, B = T.shape[-1], T.ndim - 2, T.shape[0]
    pi = stationary_context(T) if initial is None else initial
    history = torch.multinomial(pi, 1).squeeze(-1)
    tokens = [(history // C**i) % C for i in reversed(range(p))]
    weights = T.reshape(B, C**p, C)
    rows = torch.arange(B, device=T.device)
    for _ in range(max(0, length - p)):
        nxt = torch.multinomial(weights[rows, history], 1).squeeze(-1)
        tokens.append(nxt)
        history = (history % C**(p-1)) * C + nxt
    return torch.stack(tokens[:length], dim=1)
