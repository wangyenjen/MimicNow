"""Training resets without host synchronization, and carried states.

TrackingSim's indexed reset finds finished environments with ``done.nonzero()`` (one host synchronization per
vector step). The training simulator instead draws a candidate reset state for every environment each step and
writes it through the simulator's mask APIs where the episode ended: fixed shapes, the same reset distribution and
reset noise for every reset.

Carried states: a training episode that descends from its clip's first frame through the policy's own control
stores its simulator state each time it enters a new 1 s bin (one hashed slot per bin, the newest state wins). A
reset inside a clip then resumes from the state the policy itself reached in that bin instead of the reference
state, so a short training episode carries the drift accumulated since the clip's start, as the evaluator's
full-clip rollout does.

``force_timeout`` (N,) bool: truncation requests of the failure sampler (review and run-up episodes end a bin after
their target segment), shared with it; cleared where an episode ends.
"""
import torch

from .mdp import MAX_STEP_REWARD, flatten_state, unflatten_state
from .motion import CONTROL_DT
from .rotations import mat_to_quat, so3_exp

CARRY_SLOTS = 1 << 17  # hashed per-bin slots of carried simulator states


def masked_reset_class(base):
    class MaskedResetTrackingSim(base):
        start_separator = None  # feasible start states (start_state.install)

        def __init__(self, config, num_envs, motion, mdp, *args, **kwargs):
            super().__init__(config, num_envs, motion, mdp, *args, **kwargs)
            dev = self.device
            self._all_envs = torch.arange(self.N, device=dev)
            self.force_timeout = self.failure_sampler.force_timeout = torch.zeros(self.N, dtype=torch.bool, device=dev)
            # carried-state table: root position in float32, the rest (rotation, velocities, joints, action) in
            # float16; the last row is a spare that absorbs the writes of environments that store nothing
            K = CARRY_SLOTS
            self.carry_p = torch.zeros(K + 1, 3, device=dev)
            self.carry_bank = torch.zeros(K + 1, 68 + self.a_prev.shape[1], device=dev, dtype=torch.float16)
            self.carry_f = torch.full((K + 1,), -1, dtype=torch.long, device=dev)
            self.carry_win = torch.zeros(K + 1, dtype=torch.long, device=dev)
            self.carry_line = torch.zeros(self.N, dtype=torch.bool, device=dev)  # episode descends from a first frame

        def _reset_candidates(self, mask):
            """Reset frames for every environment; the failure sampler updates its targets only where ``mask`` resets."""
            frames, bins = self.sample_frames(self.N)
            frames, _ = self.failure_sampler.mix(frames, bins, self._all_envs, active=mask)
            return frames

        @torch.no_grad()
        def _carry_capture(self, S1, f, f1, a, term, clip_end):
            """Store the state of every carried episode that has just entered a new bin (one writer per slot)."""
            m, ids = self.motion, self._all_envs
            n_train = self.failure_sampler.training_envs
            b1 = m.frame_bin[f1.clamp_max(len(m.frame_bin) - 1)]
            cap = self.carry_line & (b1 != m.frame_bin[f]) & ~term & (f1 < clip_end) & (ids < n_train)
            K = CARRY_SLOTS
            slot = torch.where(cap, b1 % K, torch.full_like(b1, K))
            win = self.carry_win.fill_(-1).scatter_reduce_(0, slot, ids, reduce='amax', include_self=True)
            cap = cap & (win[slot] == ids)  # one writer per slot, so a stored row is one environment's state
            slot = torch.where(cap, slot, torch.full_like(slot, K))
            row = torch.cat((flatten_state(S1), a), -1)
            self.carry_p.index_copy_(0, slot, row[:, :3])
            self.carry_bank.index_copy_(0, slot, row[:, 3:].to(torch.float16))
            self.carry_f.index_copy_(0, slot, f1)
            self.carry_f[K] = -1

        @torch.no_grad()
        def _carry_pick(self, mask, frames, bins):
            """(use mask, stored rows, stored frames): resets inside a clip whose bin holds a carried state at or
            before the drawn frame resume from it."""
            m, ids = self.motion, self._all_envs
            n_train = self.failure_sampler.training_envs
            slot = bins % CARRY_SLOTS
            cf = self.carry_f[slot]
            inside = mask & (frames != m.clip_start[m.clip_id[frames]]) & (ids < n_train)
            use = inside & (cf >= 0) & (m.frame_bin[cf.clamp_min(0)] == bins) & (cf <= frames)
            return use, torch.cat((self.carry_p[slot], self.carry_bank[slot].float()), -1), cf

        @torch.no_grad()
        def reset_masked(self, mask):
            n, dev, m = self.N, self.device, self.motion
            frames = self._reset_candidates(mask)
            bins = m.frame_bin[frames]
            p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
            # reset noise, as TrackingSim.reset
            p = p + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.05, 0.05), torch.empty(n, device=dev).uniform_(-0.05, 0.05),
                 torch.empty(n, device=dev).uniform_(-0.01, 0.01)), -1)  # fmt: skip
            rv = torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.1, 0.1), torch.empty(n, device=dev).uniform_(-0.1, 0.1),
                 torch.empty(n, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            R = so3_exp(rv) @ R
            v = v + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.5, 0.5), torch.empty(n, device=dev).uniform_(-0.5, 0.5),
                 torch.empty(n, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            w = w + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.52, 0.52), torch.empty(n, device=dev).uniform_(-0.52, 0.52),
                 torch.empty(n, device=dev).uniform_(-0.78, 0.78)), -1)  # fmt: skip
            q = q + torch.empty_like(q).uniform_(-0.1, 0.1)
            # carried states
            at_start = frames == m.clip_start[m.clip_id[frames]]
            use, rows, cf = self._carry_pick(mask, frames, bins)
            cp, cR, cv, cw, cq, cqd = unflatten_state(rows[:, :71])
            u1, u2 = use[:, None], use[:, None, None]
            p, R, v, w = torch.where(u1, cp, p), torch.where(u2, cR, R), torch.where(u1, cv, v), torch.where(u1, cw, w)
            q, qd = torch.where(u1, cq, q), torch.where(u1, cqd, qd)
            frames = torch.where(use, cf, frames)
            self.carry_line = torch.where(mask, at_start | use, self.carry_line)
            q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
            if self.start_separator is not None:
                # only where the evaluator applies it: an episode that starts at its clip's first frame from the
                # reference; a reset inside a clip or from a carried state is left as it is
                first = at_start & ~use
                q_sep, _ = self.start_separator(q)
                q = torch.where(first[:, None], q_sep, q)
            quat = mat_to_quat(R)
            pose = torch.cat((p + self.scene.env_origins, quat[:, 1:4], quat[:, 0:1]), -1)
            self.robot.write_root_link_pose_to_sim_mask(root_pose=pose, env_mask=mask)
            self.robot.write_root_link_velocity_to_sim_mask(root_velocity=torch.cat((v, w), -1), env_mask=mask)
            self.robot.write_joint_position_to_sim_mask(position=q, env_mask=mask)
            self.robot.write_joint_velocity_to_sim_mask(velocity=qd, env_mask=mask)
            self.robot.set_joint_position_target_mask(target=q, env_mask=mask)
            column = mask[:, None]
            self.f = torch.where(mask, frames, self.f)
            self.ep_step = torch.where(mask, 0, self.ep_step)
            self.a_prev = torch.where(column, 0., self.a_prev)
            self.a_prev = torch.where(use[:, None], rows[:, 71:], self.a_prev)  # a carried state keeps its action
            self.ep_ret = torch.where(mask, 0., self.ep_ret)
            offsets = torch.empty(n, 29, device=dev).uniform_(-0.01, 0.01)
            self.xi[:, 1:30] = torch.where(column, offsets, self.xi[:, 1:30])
            # Implicit actuators are stateless; wrench composers honour the mask.
            self.robot.reset(env_mask=mask)

        def step(self, a):
            S = self.state()
            f = self.f.clone()
            xi = self.xi.clone()
            a_prev = self.a_prev.clone()
            ep_step = self.ep_step.clone()
            target = self.default_q + xi[:, 1:30] + self.alpha * a
            self.robot.set_joint_position_target_index(target=target)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(CONTROL_DT)
            S1 = self.state()
            f1 = f + 1
            r, terms = self.mdp.reward(S1, f1, a, a_prev, terms=True)
            term = self.mdp.termination(S1, f1)
            clip_end = self.motion.clip_end[self.motion.clip_id[f]]
            timeout = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps) | self.force_timeout
            done = term | timeout
            self._carry_capture(S1, f, f1, a, term, clip_end)
            out = {
                "s": flatten_state(S), "a": a.clone(), "a_prev": a_prev, "f": f, "s1": flatten_state(S1), "r": r,
                "term": term, "done": done, "ep_step": ep_step, "xi": xi, "terms": terms,
            }  # fmt: skip
            self.ep_ret += r
            self.f = f1
            self.ep_step = ep_step + 1
            self.a_prev = a.clone()
            # logging reductions over finished episodes (0-d)
            T = self.ep_step.float()
            weight = done.float()
            finished = weight.sum().clamp_min(1)
            out["ep_len"] = (T * weight).sum() / finished
            out["ep_ret_norm"] = (self.ep_ret / (T * MAX_STEP_REWARD) * weight).sum() / finished
            self.reset_masked(done)
            self.force_timeout.masked_fill_(done, False)
            return out

    MaskedResetTrackingSim.__name__ = 'Masked' + base.__name__
    return MaskedResetTrackingSim
