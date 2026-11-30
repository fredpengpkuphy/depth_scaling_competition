"""Main-paper causal Transformer, with configurable extensions (not SA-transformer)."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    """模型默认超参；训练时可在 train.py 顶部覆盖。"""
    C: int = 10             # 输入/输出状态数，与数据一致
    d_model: int = 64        # 残差流宽度
    n_layers: int = 2        # Attention + MLP 的层数
    n_heads: int = 1         # 必须整除 d_model
    d_ff: int = 256          # MLP 隐藏宽度
    mlp_depth: int = 1       # 每个 MLP 的隐藏层数
    one_hot: bool = False    # True：固定 one-hot 补零至 D，无 embedding 矩阵
    rope: bool = True
    rope_base: float = 10000.0
    dropout: float = 0.0
    bias: bool = False
    norm_affine: bool = False
    final_norm: bool = True  # matches the released implementation
    norm_eps: float = 1e-5   # LayerNorm 数值稳定项
    bos_token: bool = False  # 增加编号为 C 的 BOS，普通状态数 C 不变


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.record_bos = False      # 仅评估时启用；记录 softmax 后、dropout 前的权重
        self.bos_attention = None   # (batch, head, position)，排除 BOS 自身
        self.q = nn.Linear(c.d_model, c.d_model, bias=c.bias)
        self.k = nn.Linear(c.d_model, c.d_model, bias=c.bias)
        self.v = nn.Linear(c.d_model, c.d_model, bias=c.bias)
        # Paper's single head has no additional output projection.
        self.out = nn.Linear(c.d_model, c.d_model, bias=c.bias) if c.n_heads > 1 else nn.Identity()
        (self.v if c.n_heads == 1 else self.out).residual_projection = True

    def rotate(self, x):
        T, d = x.shape[-2:]
        freq = self.config.rope_base ** (-torch.arange(0, d, 2, device=x.device).float() / d)
        angle = torch.arange(T, device=x.device).float()[:, None] * freq[None, :]
        cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack((a*cos-b*sin, a*sin+b*cos), -1).flatten(-2)

    def forward(self, x, mask=None):
        B, T, D = x.shape
        H = self.config.n_heads
        q, k, v = [layer(x).view(B, T, H, D//H).transpose(1, 2)
                   for layer in (self.q, self.k, self.v)]
        if self.config.rope:
            q, k = self.rotate(q), self.rotate(k)
        if self.record_bos:
            with torch.no_grad():
                scores = (q.float() @ k.float().transpose(-1, -2)) / (D//H)**.5
                if mask is None:
                    causal = torch.ones(T, T, device=x.device, dtype=torch.bool).tril()
                    scores.masked_fill_(~causal, float("-inf"))
                elif mask.dtype == torch.bool:
                    scores.masked_fill_(~mask, float("-inf"))
                else:
                    scores += mask
                self.bos_attention = scores.softmax(-1)[..., 1:, 0].contiguous()
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None,
            dropout_p=self.config.dropout if self.training else 0.0)
        return self.out(z.transpose(1, 2).contiguous().view(B, T, D))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln_attn = nn.LayerNorm(c.d_model, eps=c.norm_eps, elementwise_affine=c.norm_affine)
        self.ln_mlp = nn.LayerNorm(c.d_model, eps=c.norm_eps, elementwise_affine=c.norm_affine)
        self.attn = Attention(c)
        layers = []
        for i in range(c.mlp_depth):
            layers.extend([nn.Linear(c.d_model if i == 0 else c.d_ff, c.d_ff, bias=c.bias), nn.GELU()])
        projection = nn.Linear(c.d_ff, c.d_model, bias=c.bias)
        projection.residual_projection = True
        self.mlp = nn.Sequential(*layers, projection, nn.Dropout(c.dropout))

    def forward(self, x, mask=None):
        x = x + self.attn(self.ln_attn(x), mask)
        return x + self.mlp(self.ln_mlp(x))


def initialize_weights(model, config):
    """共享 GPT-2 残差初始化；主实验默认方差与原实现相同。"""
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Embedding)):
            std = config.d_model ** -0.5
            if getattr(module, "residual_projection", False):
                std *= (2 * config.n_layers) ** -0.5
            nn.init.normal_(module.weight, std=std)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)


class Transformer(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        c = ModelConfig() if config is None else config
        self.config = c
        self.vocab_size = c.C + int(c.bos_token)
        if min(c.C, c.d_model, c.n_layers, c.n_heads, c.d_ff, c.mlp_depth) < 1:
            raise ValueError("Model dimensions and depths must be positive")
        if c.d_model % c.n_heads or (c.rope and (c.d_model // c.n_heads) % 2):
            raise ValueError("n_heads must divide d_model; RoPE needs even head width")
        if c.one_hot and c.d_model < self.vocab_size:
            raise ValueError("one_hot requires d_model >= vocabulary size")
        self.embedding = None if c.one_hot else nn.Embedding(self.vocab_size, c.d_model)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layers)])
        self.norm = nn.LayerNorm(c.d_model, eps=c.norm_eps, elementwise_affine=c.norm_affine) if c.final_norm else nn.Identity()
        self.readout = nn.Linear(c.d_model, self.vocab_size, bias=False)
        initialize_weights(self, c)

    def forward(self, tokens, targets=None, training_mode="autoregressive"):
        """返回完整 logits；CE 可选所有位置或仅最后位置（固定长度训练）。"""
        if training_mode not in ("autoregressive", "unautoregressive"):
            raise ValueError("Unknown training_mode: " + training_mode)
        c = self.config
        if self.embedding is None:
            x = F.pad(F.one_hot(tokens, self.vocab_size).to(self.readout.weight.dtype),
                      (0, c.d_model - self.vocab_size))
        else:
            x = self.embedding(tokens)
        for block in self.blocks:
            x = block(x)
        logits = self.readout(self.norm(x))
        loss = None
        if targets is not None:
            if training_mode == "autoregressive":
                loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1))
            else:
                loss = F.cross_entropy(logits[:, -1, :], targets[:, -1])
        return logits, loss
