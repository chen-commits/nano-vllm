import torch
from torch import nn
import torch.nn.functional as F


class SiluAndMul(nn.Module):

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU 激活：输入最后一维一分为二，计算 silu(gate) * up。
        x, y = x.chunk(2, -1)
        return F.silu(x) * y
