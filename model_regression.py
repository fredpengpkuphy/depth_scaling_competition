"""单 stream 向量回归；复用主模型的 attention/MLP，不采用参考论文的模型。"""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from model import Block, initialize_weights


@dataclass
class RegressionModelConfig:
    d: int = 32                 # x、y 维度
    q: int = 1                  # 末尾 query 数
    d_model: int = 64           # [x,y] 经线性投影后的宽度
    n_layers: int = 2
    n_heads: int = 1
    d_ff: int = 256
    mlp_depth: int = 1
    rope: bool = True
    rope_base: float = 10000.
    dropout: float = 0.
    bias: bool = False
    norm_affine: bool = False
    final_norm: bool = True
    norm_eps: float = 1e-5


def regression_mask(length, q, device):
    """context 双向互看且不看 query；各 query 看全部 context 和自身。"""
    N = length-q
    mask = torch.ones(length, length, device=device, dtype=torch.bool)
    mask[:N, N:] = False
    mask[N:, N:] = torch.eye(q, device=device, dtype=torch.bool)
    return mask


class RegressionTransformer(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        c = config or RegressionModelConfig()
        self.config = c
        if min(c.d, c.q, c.d_model, c.n_layers, c.n_heads, c.d_ff, c.mlp_depth) < 1:
            raise ValueError("Dimensions, query count and depths must be positive")
        if c.d_model % c.n_heads or (c.rope and c.d_model // c.n_heads % 2):
            raise ValueError("Heads must divide d_model; RoPE needs even head width")
        self.input_projection = nn.Linear(2*c.d, c.d_model, bias=c.bias)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layers)])
        self.norm = (nn.LayerNorm(c.d_model, eps=c.norm_eps, elementwise_affine=c.norm_affine)
                     if c.final_norm else nn.Identity())
        self.readout = nn.Linear(c.d_model, c.d, bias=False)
        initialize_weights(self, c)

    def forward(self, tokens, targets=None):
        """输出(B,q,d)；MSE 对 batch、query 和 d 个分量取平均。"""
        c = self.config
        if tokens.ndim != 3 or tokens.shape[-1] != 2*c.d or tokens.shape[1] <= c.q:
            raise ValueError("Expected tokens (batch,N+q,2d) with N>=1")
        # 即使调用者误传 query 标签，也不允许其进入网络。
        inputs = tokens.clone()
        inputs[:, -c.q:, c.d:] = 0
        x = self.input_projection(inputs)
        mask = regression_mask(tokens.shape[1], c.q, tokens.device)
        for block in self.blocks:
            x = block(x, mask)
        prediction = self.readout(self.norm(x[:, -c.q:]))
        if targets is not None and targets.shape != prediction.shape:
            raise ValueError("Expected targets (batch,q,d)")
        loss = None if targets is None else F.mse_loss(prediction, targets)
        return prediction, loss
