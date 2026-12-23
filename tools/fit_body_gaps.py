#!/usr/bin/env python3
"""Fit the body-gap network (mimicnow/self_collision.BodyGapNet): the 29 joint angles -> signed distance of every
collidable body pair that the motion store ever brings within 10 cm, on data/g1_description/g1_29dof.xml.

    .venv/bin/python tools/fit_body_gaps.py [--motion-dir DIR] [--out runs/gap_nets/body_gap_net.pt]

Pairs: data/g1_description/collision_pairs.json, the 402 body pairs the simulator lets collide (every pair of
collidable bodies except joint-connected ones, and except pairs that are adjacent once bodies without a joint of their
own are merged into their parent link). A pair is kept if its gap falls below 9.9 cm in some of 300,000 store frames.
Labels: MuJoCo's mj_geomDistance between the pair's collision geoms (minimum over geoms), clipped to [-0.08, 0.10] m.
Samples: 2,000,000 store frames with Gaussian joint noise of a standard deviation drawn from {0, 0.05, 0.1, 0.2} rad,
plus 250,000 poses uniform in the joint limits; 160,000 more for validation. Network: 87 inputs (normalized angles,
sin, cos) -> 3 x 512 SiLU -> one output per kept pair, the same loss and schedule as tools/fit_leg_gap.py, 20,000 steps.
Pairs whose gap stays below 3 cm on every sample (bodies two joints apart that no pose separates) are recorded as
`structural`; the clearance cost leaves them out. data/g1_description/body_gap_net.pt was made with these defaults
(324 pairs, 4 structural, near-contact validation error 2.4 mm).
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
XML = str(ROOT / "data/g1_description/g1_29dof.xml")
DMAX = 0.10
RANGE = (-0.08, 0.10)
_M = {}


def _init(pair_names):
    import mujoco
    m = mujoco.MjModel.from_xml_path(XML)
    col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    geoms = {b: [g for g in col if m.geom_bodyid[g] == b] for b in range(m.nbody)}
    ga, gb, pid = [], [], []
    for k, (a, b) in enumerate(pair_names):
        for x in geoms[m.body(a).id]:
            for y in geoms[m.body(b).id]:
                ga.append(x), gb.append(y), pid.append(k)
    ga, gb = np.array(ga), np.array(gb)
    _M.update(m=m, d=mujoco.MjData(m), mj=mujoco, ga=ga, gb=gb, pid=np.array(pid), P=len(pair_names),
              rb=m.geom_rbound[ga] + m.geom_rbound[gb])


def _labels(args):
    q_all, adr = args
    m, d, mj, ga, gb, pid, P, rb = (_M[k] for k in ("m", "d", "mj", "ga", "gb", "pid", "P", "rb"))
    out = np.full((len(q_all), P), DMAX, np.float32)
    q0 = m.qpos0.copy()
    for k, q in enumerate(q_all):
        d.qpos[:] = q0
        d.qpos[adr] = q
        mj.mj_kinematics(m, d)
        near = (np.linalg.norm(d.geom_xpos[ga] - d.geom_xpos[gb], axis=1) - rb < DMAX).nonzero()[0]
        row = out[k]
        for j in near:
            v = mj.mj_geomDistance(m, d, int(ga[j]), int(gb[j]), DMAX, None)
            if v < row[pid[j]]:
                row[pid[j]] = v
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--motion-dir", default=str(ROOT / "data/bones_seed/g1_50hz"))
    p.add_argument("--out", default=str(ROOT / "runs/gap_nets/body_gap_net.pt"))
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--workers", type=int, default=22)
    args = p.parse_args()
    import mujoco
    from mimicnow.kinematics import G1Kinematics
    from mimicnow.robot import G1_JOINT_NAMES
    from mimicnow.self_collision import BodyGapNet
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    kin = G1Kinematics("cpu")
    m = mujoco.MjModel.from_xml_path(XML)
    adr = np.array([m.jnt_qposadr[m.joint(n).id] for n in G1_JOINT_NAMES])
    pair_names = [tuple(x) for x in json.loads((ROOT / "data/g1_description/collision_pairs.json").read_text())["pairs"]]
    S = np.load(Path(args.motion_dir) / "states.npy", mmap_mode="r")  # columns 18:47 are the joint positions
    rng = np.random.default_rng(0)
    lo, hi = kin.q_lo, kin.q_hi

    def sample(n_ref, n_uni):
        rows = np.sort(rng.choice(S.shape[0], n_ref, replace=False))
        q = torch.tensor(np.asarray(S[rows, 18:47], np.float32))
        q = q + torch.randn_like(q) * torch.tensor(rng.choice([0.0, 0.05, 0.1, 0.2], (n_ref, 1)), dtype=torch.float32)
        return torch.cat((q, lo + (hi - lo) * torch.rand(n_uni, 29))).clamp(lo, hi)

    t0 = time.time()
    with mp.Pool(args.workers, initializer=_init, initargs=(pair_names,)) as pool:
        def lab(Z, n=440):
            chunks = np.array_split(Z.numpy().astype(np.float64), n)
            return torch.tensor(np.concatenate(pool.map(_labels, [(c, adr) for c in chunks])))
        rows = np.sort(rng.choice(S.shape[0], 300_000, replace=False))
        g0 = lab(torch.tensor(np.asarray(S[rows, 18:47], np.float32)))
        keep = (g0.amin(0) < 0.099).nonzero().flatten()
        print(f"{len(pair_names)} collidable body pairs, {len(keep)} come within 10 cm in the store "
              f"({int((g0.amin(0) < 0).sum())} overlap somewhere; {time.time() - t0:.0f} s)", flush=True)
        X, Xv = sample(2_000_000, 250_000), sample(150_000, 10_000)
        Y, Yv = lab(X)[:, keep].clamp(*RANGE), lab(Xv)[:, keep].clamp(*RANGE)
    structural = (torch.maximum(Y.amax(0), Yv.amax(0)) < 0.03).nonzero().flatten().tolist()
    names = [pair_names[int(i)] for i in keep]
    print(f"labels in {time.time() - t0:.0f} s; structural pairs: {[names[i] for i in structural]}", flush=True)
    X, Y, Xv, Yv = X.to(dev), Y.to(dev), Xv.to(dev), Yv.to(dev)
    net = BodyGapNet(len(keep), args.width).to(dev)
    net.lo.copy_(lo)
    net.span.copy_(hi - lo)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=args.steps)
    for it in range(args.steps):
        i = torch.randint(0, len(X), (8192,), device=dev)
        y = Y[i]
        w = 1. + 4. * (y < 0.06).float()
        loss = (w * torch.nn.functional.smooth_l1_loss(net(X[i]), y, beta=0.005, reduction="none")).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % 5000 == 0 or it == args.steps - 1:
            with torch.no_grad():
                e = (net(Xv) - Yv).abs()
                near = Yv < 0.06
            print(f"it {it}: validation mean abs error {1e3 * float(e.mean()):.2f} mm, near contact {1e3 * float(e[near].mean()):.2f} mm, "
                  f"p99 {1e3 * float(e[near].quantile(.99)):.1f} mm ({time.time() - t0:.0f} s)", flush=True)
    with torch.no_grad():
        e = (net(Xv) - Yv).abs()
        near = Yv < 0.06
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.cpu().state_dict(), "n_pairs": len(keep), "width": args.width, "pair_names": names,
                "near_contact_error_m": float(e[near].mean()), "near_contact_p99_m": float(e[near].quantile(.99)),
                "structural": structural}, out)
    print(f"saved {out}: {len(keep)} pairs, {len(structural)} structural, near-contact error {1e3 * float(e[near].mean()):.2f} mm")


if __name__ == "__main__":
    main()
