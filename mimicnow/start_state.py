"""Feasible start states on a robot with self-collisions (P_init).

A reset writes a reference frame into the simulator. In about 300 of the 129,514 clips the first frame has the two legs
touching or inside each other (up to 9.5 cm): a state the robot cannot be in; the simulator's first step then throws
the legs apart. `install(env, kin, gap)` wraps the environment's reset: after the reference state is written, the leg
joints of every reset environment whose legs are closer than `gap` are moved by the smallest joint change that
restores the gap (a few Gauss-Newton steps on the fitted leg-gap network), and written again. The reference, the
reward, the termination and the physics are unchanged, and training and evaluation resets use the same rule."""
import os

import torch

from .robot import DATA_DIR, G1_JOINT_NAMES
from .self_collision import LegGapNet

LEG_GAP_NET = os.path.join(DATA_DIR, "g1_description", "leg_gap_net.pt")


class LegSeparator:
    def __init__(self, kin, device, gap=0.01, steps=12, path=None):
        ck = torch.load(path or LEG_GAP_NET, map_location="cpu", weights_only=False)
        self.net = LegGapNet().to(device)
        self.net.load_state_dict(ck["state"])
        self.net.requires_grad_(False)
        self.leg = torch.tensor([i for i, n in enumerate(G1_JOINT_NAMES) if any(k in n for k in ("hip", "knee", "ankle"))], device=device)
        self.lo, self.hi = kin.q_lo[self.leg], kin.q_hi[self.leg]
        self.gap, self.steps = float(gap), steps

    @torch.no_grad()
    def __call__(self, q):
        """q (n, 29) -> q with the legs at least `gap` apart, and the mask of rows that were moved."""
        x = q[:, self.leg].float().clone()
        g0, _ = self.net.value_and_grad(x)
        moved = g0 < self.gap
        if not bool(moved.any()):
            return q, moved
        y = x[moved]
        for _ in range(self.steps):
            g, dg = self.net.value_and_grad(y)
            need = (self.gap + 0.002 - g).clamp_min(0.)
            y = torch.minimum(torch.maximum(y + (need / dg.pow(2).sum(-1).clamp_min(1e-6)).unsqueeze(-1) * dg, self.lo), self.hi)
        out = q.clone()
        idx = moved.nonzero().flatten()
        out[idx[:, None], self.leg[None, :]] = y.to(out.dtype)
        return out, moved


def install(env, kin, gap=0.01, path=None):
    """Wrap ``env.reset`` with the leg separation; ``path`` is the leg-gap network (default data/g1_description)."""
    sep = LegSeparator(kin, env.device, gap, path=path)
    reset = env.reset

    def reset_feasible(env_ids, *args, **kwargs):
        reset(env_ids, *args, **kwargs)
        if len(env_ids) == 0:
            return
        q2, moved = sep(env.robot.data.joint_pos.torch[env_ids])
        if bool(moved.any()):
            ids = env_ids[moved]
            env.robot.write_joint_position_to_sim_index(position=q2[moved], env_ids=ids)
            env.robot.set_joint_position_target_index(target=q2[moved], env_ids=ids)

    env.reset = reset_feasible
    env.start_separator = sep  # the masked training reset (masked_reset.py) applies it to the state it writes
    print(f"start states: legs closer than {100 * gap:g} cm at a reset are moved apart (smallest joint change)", flush=True)
    return sep
