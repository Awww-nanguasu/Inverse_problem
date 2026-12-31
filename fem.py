"""界面拟合 P1 有限元。固定网格上先消去内部节点，训练时只解界面系统。"""

import numpy as np
import torch
from scipy.sparse.linalg import splu

from fealpy.backend import backend_manager as bm
from fealpy.fem import BilinearForm, LinearForm, ScalarDiffusionIntegrator, ScalarSourceIntegrator
from fealpy.functionspace import LagrangeFESpace
from fealpy.mesh import TriangleMesh, UniformMesh2d


def fitted_mesh(problem, h):
    bm.set_backend("pytorch")
    x0, x1, y0, y1 = problem.box
    nx, ny = round((x1-x0)/h), round((y1-y0)/h)
    if min(nx, ny) < 8 or not np.allclose((nx*h, ny*h), (x1-x0, y1-y0)):
        raise ValueError("h must divide both box lengths, with at least 8 cells per axis.")
    grid = UniformMesh2d((0, nx, 0, ny), h=(h, h), origin=(x0, y0), ftype=torch.float64)
    mesh = TriangleMesh.interfacemesh_generator(grid, problem.level)
    inside = problem.level(mesh.node[mesh.cell].mean(1)) < 0
    adj = mesh.face_to_cell()
    edges = mesh.edge[inside[adj[:, 0]] != inside[adj[:, 1]]].long()
    if not edges.numel():
        raise ValueError("No fitted interface. Reduce h.")
    return mesh, inside, edges


def interface_mass(node, edges):
    """P1 边质量矩阵，局部矩阵为 |e|/6 * [[2, 1], [1, 2]]。"""
    gamma, local = torch.unique(edges, return_inverse=True)
    length = torch.linalg.vector_norm(node[edges[:, 0]] - node[edges[:, 1]], dim=1)
    mass = node.new_zeros((len(gamma), len(gamma)))
    for i in range(2):
        for j in range(2):
            mass.index_put_((local[:, i], local[:, j]),
                            length / (3 if i == j else 6), accumulate=True)
    return gamma, mass


class Forward:
    def __init__(self, problem, h=None, beta_in=1., beta_out=1.):
        self.problem = problem
        self.h = problem.h if h is None else h
        self.beta_in, self.beta_out = beta_in, beta_out
        mesh, self.inside, self.edges = fitted_mesh(problem, self.h)
        self.node, self.cell = mesh.node, mesh.cell.long()
        self.gamma, self.mass = interface_mass(self.node, self.edges)
        self.points = self.node[self.gamma]
        self.angle = torch.atan2(self.points[:, 1], self.points[:, 0])
        # 界面网格离散圆弧。将取解析值的位置投影至真实圆周。
        self.circle = problem.radius * self.points / self.points.norm(dim=1, keepdim=True)
        self.boundary = mesh.boundary_node_flag()
        self.active = ~self.boundary[self.gamma]
        self.trace_ids = self.gamma[self.active]
        bulk_mask = ~self.boundary
        bulk_mask[self.gamma] = False
        self.bulk = torch.where(bulk_mask)[0]

        space = LagrangeFESpace(mesh, p=1)
        beta = torch.where(self.inside, self.node.new_tensor(beta_in), self.node.new_tensor(beta_out))
        diffusion = ScalarDiffusionIntegrator(coef=beta)
        bilinear = BilinearForm(space)
        bilinear.add_integrator(diffusion)
        self.A = bilinear.assembly().to_scipy().tocsr()

        bary, _ = mesh.quadrature_formula(4, "cell").get_quadrature_points_and_weights()
        source = problem.source(mesh.bc_to_point(bary), self.inside[:, None], beta_in, beta_out)
        linear = LinearForm(space)
        linear.add_integrator(ScalarSourceIntegrator(source, q=4))
        load = linear.assembly()

        # 令 u=v+ell。ell 只在内侧界面节点取 -g_D，故 v 的迹为 u+。
        self.lift = self.node.new_zeros(len(self.node))
        if problem.name == "jump":
            self.lift[self.gamma] = -problem.jump(self.circle)
            cells = self.cell[self.inside]
            local = diffusion.assembly(space)[self.inside]
            action = torch.einsum("cij,cj->ci", local, self.lift[cells])
            load.index_add_(0, cells.flatten(), -action.flatten())

        # 正问题约定：a(v,w)=(f,w)-<g_N,w>-a(ell,w)，再消去已知外边界。
        self.boundary_value = self.node.new_zeros(len(self.node))
        p = self.node[self.boundary]
        minus, plus = problem.traces(p)
        self.boundary_value[self.boundary] = torch.where(problem.level(p) < 0, minus, plus)
        self.rhs = load - torch.from_numpy(self.A @ self.boundary_value.numpy())
        self._condense()

    def _condense(self):
        """消去非界面自由度 I；不形成全域稠密矩阵或显式逆矩阵。"""
        i, g = self.bulk.numpy(), self.trace_ids.numpy()
        self.lu = splu(self.A[i][:, i].tocsc())
        self.Aig = self.A[i][:, g].tocsc()
        self.bi = self.rhs[i].numpy()
        self.reduced_load = self.rhs[g] - torch.from_numpy(self.Aig.T @ self.lu.solve(self.bi))
        schur = self.A[g][:, g].toarray()
        for start in range(0, len(g), 16):
            block = slice(start, start + 16)
            schur[:, block] -= self.Aig.T @ self.lu.solve(self.Aig[:, block].toarray())
        self.factor = torch.linalg.cholesky(torch.from_numpy(schur))

    def setup_trace(self, device="cpu"):
        """固定的分解和载荷只传输一次；梯度通过 PyTorch 的求解器传回网络。"""
        factor = self.factor.to(device)
        rhs = self.reduced_load.to(device)
        mass = self.mass[self.active].to(device)

        def solve(flux):
            return torch.cholesky_solve((rhs - mass @ flux)[:, None], factor).squeeze(1)
        return solve

    def reconstruct(self, trace):
        """回代域内状态，返回同一套网格节点的内外两侧取值。"""
        v = self.boundary_value.clone()
        v[self.trace_ids] = trace.detach().cpu()
        v[self.bulk] = torch.from_numpy(self.lu.solve(self.bi - self.Aig @ v[self.trace_ids].numpy()))
        return v + self.lift, v
