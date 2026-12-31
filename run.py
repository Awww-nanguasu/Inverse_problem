"""二维椭圆界面反问题：运行、评价和导出组图。"""

import argparse
import csv
import math
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from fem import Forward
from inverse import fit, sample
from problems import CASES


def save_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)


def report(fem, result, out, reference, states):
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out/"loss.csv", ("step", "loss", "observation_mse"), result.history)
    angle = fem.angle.numpy()
    order = np.argsort(angle)
    sensors = torch.where(fem.active)[0][result.index]
    save_csv(out/"observations.csv", ("x", "y", "observed_u_plus", "fem_u_plus"),
             torch.column_stack((fem.points[sensors], result.observed,
                                 result.trace[result.index])).tolist())
    save_csv(out/"flux.csv", ("angle_rad", "x", "y", "gN_exact", "gN_pred", "abs_error"),
             torch.column_stack((fem.angle, fem.points, reference, result.flux,
                                 (reference-result.flux).abs()))[order].tolist())
    node, cell = fem.node.numpy(), fem.cell.numpy()
    np.savez_compressed(out/"state.npz", node=node, cell=cell, inside=fem.inside.numpy(),
                        interface=fem.edges.numpy(), u_minus=states[0].numpy(),
                        u_plus=states[1].numpy())

    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    # 同一界面节点的两侧值不同，因此按子域分别画，避免跨跃变插值。
    u = torch.where(fem.inside[:, None], states[0][cell], states[1][cell])
    for mask, values in zip((fem.inside, ~fem.inside), states):
        pc = ax.tripcolor(node[:, 0], node[:, 1], cell[mask.numpy()], values.numpy(),
                          shading="gouraud", cmap="viridis", vmin=u.min(), vmax=u.max())
    fig.colorbar(pc, ax=ax, shrink=0.86)
    ax.scatter(*fem.points[sensors].T.numpy(), s=6, color="#ff6b35")
    ax.set(xlabel="x", ylabel="y", title="State and sensors", aspect="equal")
    bx.plot(angle[order], reference[order], label="Exact", color="#1c5279", lw=2.7)
    bx.plot(angle[order], result.flux[order], "--", label="Recovered", color="#db5814")
    bx.set(xlabel="Polar angle (rad)", ylabel=r"$g_N$", title="Interface flux jump")
    bx.margins(y=0.18)
    bx.legend(loc="upper center", ncols=2, frameon=False, fontsize=9)
    steps, loss, mse = np.array(result.history).T
    cx.semilogy(steps, loss, label="Loss", color="#1c5279")
    if not np.array_equal(loss, mse):
        cx.semilogy(steps, mse, label="Observation MSE", color="#db5814")
        cx.legend()
    cx.set(xlabel="Adam updates", ylabel="Loss", title="Convergence")
    for panel in (bx, cx):
        panel.grid(alpha=0.2)
    fig.suptitle(f"{fem.problem.name}   /   h = {fem.h:g}   /   {len(sensors)} observations")
    fig.savefig(out/"result.png", dpi=150)
    plt.close(fig)


def run_case(args, case, n):
    start = perf_counter()
    fem = Forward(case, args.h, args.beta_in, args.beta_out)
    idx, data = sample(fem, n)
    q = None
    if args.q_weight:
        # 仅在显式启用附加标量观测时使用合成总通量。
        q = float(fem.mass.sum(0) @ case.flux(fem.circle, args.beta_in, args.beta_out))
    ready = perf_counter()
    result = fit(fem, idx, data, steps=args.steps, lr=args.lr, seed=args.seed,
                 device=args.device, total_flux=q, q_weight=args.q_weight)
    trained = perf_counter()
    states = fem.reconstruct(result.trace)
    solved = perf_counter()
    exact = case.flux(fem.circle, args.beta_in, args.beta_out)
    diff = result.flux - exact
    rel = float((diff @ fem.mass @ diff / (exact @ fem.mass @ exact)).sqrt())
    u_in, u_out = case.traces(fem.node)
    nodal_error = torch.where(fem.inside[:, None], (states[0]-u_in)[fem.cell],
                              (states[1]-u_out)[fem.cell])
    row = dict(case=case.name, samples=n, h=fem.h, radius=case.radius,
               beta_in=args.beta_in, beta_out=args.beta_out, device=args.device,
               steps=args.steps, lr=args.lr, seed=args.seed, q_weight=args.q_weight,
               total_flux=q, nodes=len(fem.node), triangles=len(fem.cell),
               initial_mse=result.history[0][2], final_mse=result.history[-1][2],
               flux_rel_l2=rel, flux_max_abs=float(diff.abs().max()),
               state_max_abs=float(nodal_error.abs().max()),
               setup_s=ready-start, train_s=trained-ready, total_s=solved-start)
    report(fem, result, args.output/f"{case.name}_n{n}", exact, states)
    print(f"{case.name:10} n={n}: MSE {row['initial_mse']:.3e} -> {row['final_mse']:.3e}, "
          f"flux relative L2 {rel:.3%}, state max error {row['state_max_abs']:.3e}, "
          f"{row['total_s']:.2f} s", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["both", *CASES], default="both")
    parser.add_argument("--samples", type=int, nargs="+", default=[50])
    parser.add_argument("--h", type=float, help="Background spacing (default: case-specific)")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=8888)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--beta-in", type=float, default=1.)
    parser.add_argument("--beta-out", type=float, default=1.)
    parser.add_argument("--q-weight", type=float, default=0.,
                        help="Optional synthetic total flux penalty; disabled by default")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    positive = [args.steps, args.lr, *args.samples, args.beta_in, args.beta_out]
    if args.h is not None:
        positive.append(args.h)
    if not all(math.isfinite(x) and x > 0 for x in positive):
        parser.error("Expected finite positive values for h, samples, steps, lr, beta.")
    if not math.isfinite(args.q_weight) or args.q_weight < 0:
        parser.error("--q-weight must be finite and nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu.")
    torch.set_num_threads(1)
    cases = CASES.values() if args.case == "both" else [CASES[args.case]]
    rows = [run_case(args, case, n) for case in cases for n in dict.fromkeys(args.samples)]
    save_csv(args.output/"summary.csv", rows[0].keys(), [row.values() for row in rows])


if __name__ == "__main__":
    main()
