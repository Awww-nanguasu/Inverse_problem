"""由稀疏电势观测反演通量。网络和 Adam 训练源自 LA-FEM/example_2d。"""

import math
from dataclasses import dataclass

import torch
from torch import nn


class MLP(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Linear(2, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, p):
        return super().forward(p).squeeze(-1)


@dataclass
class Result:
    index: torch.Tensor
    observed: torch.Tensor
    flux: torch.Tensor
    trace: torch.Tensor
    history: list


def sample(fem, count):
    """按极角排序，将自由界面节点等分为 count 组，每组取一个中间节点。"""
    order = torch.argsort(fem.angle[fem.active])
    if not 1 <= count <= len(order):
        raise ValueError(f"Requested {count} observations, but only {len(order)} free "
                         "interface nodes. Reduce --h or --samples.")
    ranks = ((2 * torch.arange(count) + 1) * len(order)) // (2 * count)
    index = order[ranks]
    observed = fem.problem.traces(fem.circle[fem.active][index])[1]
    return index, observed


def fit(fem, index, observed, *, steps=4000, lr=0.01, seed=8888, device="cpu",
        q_weight=0., total_flux=None):
    if q_weight > 0 and total_flux is None:
        raise ValueError("The total flux must be supplied for the optional constraint.")
    torch.manual_seed(seed)
    network = MLP().to(device=device, dtype=torch.float64)
    optimizer = torch.optim.Adam(network.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    points = fem.points.to(device)
    weights = fem.mass.sum(dim=0).to(device)
    solve = fem.setup_trace(device)
    idx, data = index.to(device), observed.to(device)
    history = []

    def evaluate():
        flux = network(points)
        trace = solve(flux)
        mse = (trace[idx] - data).square().mean()
        loss = mse
        if q_weight > 0:
            loss = mse + q_weight * (weights @ flux - total_flux).square()
        return loss, mse, flux, trace

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss, mse, _, _ = evaluate()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 10 == 0:
            history.append((step, loss.item(), mse.item()))

    # 最后更新参数后重新求解，保持导出的状态、通量和损失属于同一迭代。
    with torch.no_grad():
        loss, mse, flux, trace = evaluate()
        history.append((steps, loss.item(), mse.item()))
    if not math.isfinite(loss.item()):
        raise FloatingPointError("Training diverged; reduce --lr.")
    return Result(index, observed, flux.cpu(), trace.cpu(), history)
