#!/usr/bin/env python3
"""Fit the leg-gap network (mimicnow/self_collision.LegGapNet): the twelve leg joint angles -> smallest signed distance
between a left-leg and a right-leg collision geom of data/g1_description/g1_29dof.xml.

    .venv/bin/python tools/fit_leg_gap.py [--motion-dir DIR] [--out runs/gap_nets/leg_gap_net.pt]

Labels: MuJoCo's mj_geomDistance on the MJCF's collision geoms (the convex hulls the simulator collides), clipped to
[-0.08, 0.10] m. Samples: 5,000,000 leg poses from frames of the motion store, each with Gaussian joint noise of a
standard deviation drawn from {0, 0.05, 0.15, 0.3} rad (the policy's deviations), plus 600,000 poses uniform in the
joint limits; 220,000 more from the same distribution for validation. Network: 36 inputs (normalized angles, sin,
cos) -> 3 x 384 SiLU -> 1, smooth-L1 loss (beta 5 mm) weighted 5x below 6 cm, AdamW with a one-cycle schedule,
40,000 steps of 8,192. data/g1_description/leg_gap_net.pt was made with these defaults (near-contact validation error
3.9 mm). Labelling runs on the CPU (--workers processes).
"""
import argparse
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
XML = str(ROOT / "data/g1_description/g1_29dof.xml")
DMAX = 0.12
RANGE = (-0.08, 0.10)
_M = {}


def _init():
    import mujoco
    m = mujoco.MjModel.from_xml_path(XML)
    leg = lambda b, side: side in b and any(k in b for k in ("hip", "knee", "ankle"))  # noqa: E731
    col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    _M.update(m=m, d=mujoco.MjData(m), mj=mujoco,
              L=[g for g in col if leg(m.body(m.geom_bodyid[g]).name, "left")],
              R=[g for g in col if leg(m.body(m.geom_bodyid[g]).name, "right")])


def _labels(args):
    q_all, adr = args
    m, d, L, R, mj = _M["m"], _M["d"], _M["L"], _M["R"], _M["mj"]
    out = np.empty(len(q_all), np.float32)
    q0 = m.qpos0.copy()
    for k, q in enumerate(q_all):
        d.qpos[:] = q0
        d.qpos[adr] = q
        mj.mj_kinematics(m, d)
        best = DMAX
        for a in L:
            for b in R:
                if np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) - m.geom_rbound[a] - m.geom_rbound[b] > best:
                    continue  # bounding spheres already farther apart than the best pair
                best = min(best, mj.mj_geomDistance(m, d, a, b, DMAX, None))
        out[k] = best
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--motion-dir", default=str(ROOT / "data/bones_seed/g1_50hz"))
    p.add_argument("--out", default=str(ROOT / "runs/gap_nets/leg_gap_net.pt"))
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    import mujoco
    from mimicnow.kinematics import G1Kinematics
    from mimicnow.robot import G1_JOINT_NAMES
    from mimicnow.self_collision import LegGapNet
    torch.manual_seed(0)
    torch.set_num_threads(8)
    kin = G1Kinematics("cpu")
    LEG = [i for i, n in enumerate(G1_JOINT_NAMES) if any(k in n for k in ("hip", "knee", "ankle"))]
    m = mujoco.MjModel.from_xml_path(XML)
    adr = np.array([m.jnt_qposadr[m.joint(G1_JOINT_NAMES[i]).id] for i in LEG])
    lo, hi = kin.q_lo[LEG], kin.q_hi[LEG]
    S = np.load(Path(args.motion_dir) / "states.npy", mmap_mode="r")  # columns 18:47 are the joint positions
    rng = np.random.default_rng(0)

    def sample(n_ref, n_uni):
        rows = np.sort(rng.choice(S.shape[0], n_ref, replace=False))
        q = torch.tensor(np.asarray(S[rows, 18:47], np.float32))[:, LEG]
        q = q + torch.randn_like(q) * torch.tensor(rng.choice([0.0, 0.05, 0.15, 0.3], (n_ref, 1)), dtype=torch.float32)
        return torch.cat((q, lo + (hi - lo) * torch.rand(n_uni, 12))).clamp(lo, hi)

    t0 = time.time()
    X, Xv = sample(5_000_000, 600_000), sample(200_000, 20_000)
    with mp.Pool(args.workers, initializer=_init) as pool:
        def lab(Z):
            chunks = np.array_split(Z.numpy().astype(np.float64), 560)
            return torch.tensor(np.concatenate(pool.map(_labels, [(c, adr) for c in chunks])))
        Y, Yv = lab(X), lab(Xv)
    print(f"labels: {len(X):,} train, {len(Xv):,} validation in {time.time() - t0:.0f} s; "
          f"share below 3 cm {float((Y < .03).float().mean()):.3f}, below 0 {float((Y < 0).float().mean()):.3f}", flush=True)
    net = LegGapNet()
    net.lo.copy_(lo)
    net.span.copy_(hi - lo)
    clip = lambda y: y.clamp(*RANGE)  # noqa: E731
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=args.steps)
    for it in range(args.steps):
        i = torch.randint(0, len(X), (8192,))
        y = clip(Y[i])
        w = 1. + 4. * (y < 0.06).float()
        loss = (w * torch.nn.functional.smooth_l1_loss(net(X[i]), y, beta=0.005, reduction="none")).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % 6000 == 0 or it == args.steps - 1:
            with torch.no_grad():
                e = (net(Xv) - clip(Yv)).abs()
                near = Yv < 0.06
            print(f"it {it}: validation mean abs error {1e3 * float(e.mean()):.2f} mm, near contact (< 6 cm) "
                  f"{1e3 * float(e[near].mean()):.2f} mm, p99 {1e3 * float(e[near].quantile(.99)):.1f} mm ({time.time() - t0:.0f} s)", flush=True)
    with torch.no_grad():
        e = (net(Xv) - clip(Yv)).abs()
        near = Yv < 0.06
        side = ((net(Xv) < 0.03) == (Yv < 0.03)).float().mean()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "leg_joints": LEG, "mean_abs_error_m": float(e.mean()),
                "near_contact_error_m": float(e[near].mean()), "near_contact_p99_m": float(e[near].quantile(.99)),
                "agree_3cm": float(side), "train_samples": len(X)}, out)
    print(f"saved {out}: near-contact error {1e3 * float(e[near].mean()):.2f} mm, p99 {1e3 * float(e[near].quantile(.99)):.1f} mm, "
          f"agreement on gap < 3 cm {float(side):.4f}")


if __name__ == "__main__":
    main()
