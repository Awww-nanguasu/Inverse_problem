"""LA-FEM 的两个二维解析算例。法向为圆内 (-) 指向圆外 (+)。"""

from dataclasses import dataclass
from math import pi

import torch


@dataclass(frozen=True)
class Problem:
    name: str
    box: tuple[float, float, float, float]
    radius: float
    h: float

    def level(self, p):
        return p.square().sum(dim=-1) - self.radius**2

    def traces(self, p):
        """返回 (u-, u+)，在界面上显式区分两侧，不依赖浮点数的正负。"""
        x, y = p.unbind(-1)
        if self.name == "continuous":
            return torch.zeros_like(x), -x + self.radius**2 * x / (x*x + y*y)
        return torch.sin(pi*x) * torch.sin(pi*y), x*x + x*y + y*y

    def jump(self, p):
        minus, plus = self.traces(p)
        return plus - minus

    def source(self, p, inside, beta_in, beta_out):
        """-div(beta grad u)，按三角形所属区域取值。"""
        if self.name == "continuous":
            return torch.zeros_like(p[..., 0])
        return torch.where(inside, 2*pi**2 * beta_in * self.traces(p)[0], -4.0 * beta_out)

    def flux(self, p, beta_in=1.0, beta_out=1.0):
        """解析 g_N = beta+ du+/dn - beta- du-/dn，仅在真实界面上使用。"""
        x, y = p.unbind(-1)
        if self.name == "continuous":
            return -2 * beta_out * x / self.radius
        dn_out = ((2*x + y)*x + (2*y + x)*y) / self.radius
        dn_in = pi * (x*torch.cos(pi*x)*torch.sin(pi*y)
                      + y*torch.sin(pi*x)*torch.cos(pi*y)) / self.radius
        return beta_out * dn_out - beta_in * dn_in


CASES = {
    "continuous": Problem("continuous", (1., 10., -10., 10.), 2.1, 0.1),
    "jump": Problem("jump", (-2., 2., -2., 2.), pi/2, 0.05),
}
