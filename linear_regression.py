"""有限 x/B 池上的向量线性回归 ICL；仅参考论文公式(1)–(4)，取 O=I。"""
from dataclasses import dataclass
import torch


@dataclass
class RegressionDataConfig:
    d: int = 32                 # x、y 的维度；B 为 d×d
    C: int = 1000               # 固定输入池大小
    K: int = 128                # 固定任务矩阵数
    N: int = 64                 # 有标签的 context token 数
    q: int = 1                  # 无标签的 query token 数；总长度 N+q
    a: float = 0.               # 输入协方差谱指数
    b: float = 0.               # B 的每列协方差谱指数
    x_scale: float = 1.          # lambda_j = x_scale * j**(-a)
    beta_scale: float = 1.       # omega_j = beta_scale/d * j**(-b)
    x_seed: int = 0              # 独立固定随机流，避免 C/K 互相影响
    beta_seed: int = 1
    batch_size: int = 128
    device: str = "cpu"


class RegressionSampler:
    def __init__(self, config=None):
        c = config or RegressionDataConfig()
        self.config = c
        if min(c.d, c.C, c.K, c.N, c.q, c.batch_size) < 1 or c.N+c.q > c.C:
            raise ValueError("Require positive dimensions/counts and N+q <= C")
        if min(c.a, c.b) < 0 or min(c.x_scale, c.beta_scale) <= 0:
            raise ValueError("Require a,b >= 0 and positive covariance scales")
        j = torch.arange(1, c.d+1, dtype=torch.float32)
        self.input_variance = (c.x_scale * j.pow(-c.a)).to(c.device)
        self.beta_variance = (c.beta_scale / c.d * j.pow(-c.b)).to(c.device)
        # 固定池在 CPU 按独立种子采样，再移动设备；不消耗训练随机流。
        gx = torch.Generator().manual_seed(c.x_seed)
        gb = torch.Generator().manual_seed(c.beta_seed)
        self.x_pool = (torch.randn(c.C, c.d, generator=gx)
                       * self.input_variance.cpu().sqrt()).to(c.device)
        # 每次采一个矩阵，确保改变 K 后仍使用同一任务序列的前 K 项。
        self.beta_pool = torch.stack([
            torch.randn(c.d, c.d, generator=gb) for _ in range(c.K)
        ]).to(c.device) * self.beta_variance.sqrt()[None, :, None]

    def sample_betas(self, count):
        """独立列 B[:,r]~N(0,Omega)；只用于构建新任务评估数据。"""
        c = self.config
        return torch.randn(count, c.d, c.d, device=c.device) * self.beta_variance.sqrt()[None, :, None]

    @torch.no_grad()
    def get_batch(self, batch_size=None, fresh=False, return_indices=False):
        """返回 tokens:(B,N+q,2d)、targets:(B,q,d)。

        每条序列只有一个任务矩阵；context/query 无放回抽自同一 x 池。
        fresh=True 只更换 B，x 池不变。query 标签置零，真值单独返回。
        """
        c = self.config
        size = c.batch_size if batch_size is None else batch_size
        if size < 1:
            raise ValueError("batch_size must be positive")
        if fresh:
            betas = self.sample_betas(size)
            task_ids = torch.full((size,), -1, device=c.device, dtype=torch.long)
        else:
            task_ids = torch.randint(c.K, (size,), device=c.device)
            betas = self.beta_pool[task_ids]
        # 随机键的排序给出均匀排列；前 N+q 项互不重复。
        indices = torch.rand(size, c.C, device=c.device).argsort(-1)[:, :c.N+c.q]
        x = self.x_pool[indices]
        y = torch.bmm(x, betas)  # 行向量写法 x @ B，等价于列向量 y=B.T @ x
        targets = y[:, c.N:].clone()
        y[:, c.N:] = 0
        tokens = torch.cat((x, y), dim=-1)
        result = (tokens, targets)
        return (*result, indices, task_ids) if return_indices else result
