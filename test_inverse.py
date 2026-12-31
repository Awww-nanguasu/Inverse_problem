"""独立检查符号、跳跃、消元、梯度与小规模反演。"""

import unittest

import numpy as np
from scipy.sparse.linalg import spsolve
import torch

from fem import Forward
from inverse import fit, sample
from problems import CASES


class InverseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.models = {name: Forward(case, beta_in=2.) for name, case in CASES.items()}

    def test_flux_matches_radial_derivatives(self):
        for fem in self.models.values():
            p = fem.circle.clone().requires_grad_()
            minus, plus = fem.problem.traces(p)
            grad = torch.autograd.grad((plus - 2*minus).sum(), p)[0]
            derivative = (grad * p / fem.problem.radius).sum(-1)
            torch.testing.assert_close(fem.problem.flux(p, 2.), derivative)

    def test_solution_and_jump(self):
        for fem in self.models.values():
            f = fem.problem.flux(fem.circle, 2.)
            um, up = fem.reconstruct(fem.setup_trace()(f))
            torch.testing.assert_close((up-um)[fem.gamma], fem.problem.jump(fem.circle),
                                       atol=1e-7, rtol=1e-7)
            for mask, u, ref in zip((fem.inside, ~fem.inside), (um, up),
                                    fem.problem.traces(fem.node)):
                self.assertLess(float((u-ref)[fem.cell[mask]].abs().max()), 0.01)

    def test_condensation_and_gradient(self):
        for fem in self.models.values():
            f = torch.sin(fem.angle).requires_grad_()
            solve = fem.setup_trace()
            v = solve(f)
            # 不经过 Schur 补：直接解完整自由度系统。
            free = ~fem.boundary.numpy()
            rhs = fem.rhs.clone()
            rhs[fem.gamma] -= fem.mass @ f.detach()
            full = np.zeros(len(free))
            full[free] = spsolve(fem.A[free][:, free], rhs.numpy()[free])
            torch.testing.assert_close(v, torch.from_numpy(full)[fem.trace_ids])
            direction = torch.cos(fem.angle)
            grad = torch.autograd.grad(v.square().mean(), f)[0]
            eps = 1e-5
            fd = (solve(f+eps*direction).square().mean()
                  - solve(f-eps*direction).square().mean()) / (2*eps)
            torch.testing.assert_close(fd, grad @ direction, rtol=1e-6, atol=1e-8)

    def test_observations_and_training(self):
        for fem in self.models.values():
            index, y = sample(fem, 50)
            self.assertEqual(index.unique().numel(), 50)
            self.assertFalse(fem.boundary[fem.trace_ids[index]].any())
            with self.assertRaises(ValueError):
                sample(fem, len(fem.trace_ids) + 1)
            result = fit(fem, index, y, steps=100)
            self.assertLess(result.history[-1][2], result.history[0][2] * 0.1)
            torch.testing.assert_close(result.trace, fem.setup_trace()(result.flux))


if __name__ == "__main__":
    unittest.main()
