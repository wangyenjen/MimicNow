"""Paired local search in the held-out simulator environments, whose transitions enter the training replay.

Every round of ``horizon`` collection steps, ``groups`` anchor states are each copied into ``variants`` simulator
environments that share all physical parameters:

* opening anchors (share ``opening_share``): a clip's first reference frame at rest, exactly as the evaluator starts
  every clip (zero previous action, nominal friction and centre of mass, no joint offsets, clean observations),
  clips drawn in proportion to the failure hazard of their first bin;
* hazard anchors: live training states copied (with their previous action) from training environments whose
  current bin has a high failure hazard.

Variant 0 runs the deterministic policy; variant k adds a constant action offset delta_k ~ N(0, sigma^2) for the
first ``push`` steps and then runs the policy. Each anchor starts a fresh episode in replay, so the world model sees
the dynamics around the policy's actions where it fails, and from the evaluator's initial states.
"""
import torch

from .rotations import mat_to_quat


class LocalSearch:
    """Collector side: anchors and perturbed actions of the search environments."""

    def __init__(self, env, training_envs, groups, variants, horizon, push, sigma, opening_share=0.5,
                 hazard_source=None):
        dev = env.device
        self.env, self.n, self.G, self.K, self.L, self.T = env, training_envs, groups, variants, horizon, push
        self.sigma = sigma
        self.hazard_source = hazard_source  # callable() -> per-bin hazard, or None (uniform)
        self.ids = torch.arange(training_envs, training_envs + groups * variants, device=dev)
        self.group_of = torch.arange(groups * variants, device=dev) // variants
        self.variant_of = torch.arange(groups * variants, device=dev) % variants
        self.n_open = int(round(opening_share * groups))
        self.opening = self.group_of < self.n_open
        self.t = 0
        self.into_replay = True  # search transitions enter the training replay (episodes cut at anchor jumps)
        self.just_ended = False
        robot = env.robot
        # Every variant of a group shares its physics with the group's variant 0; opening groups use the
        # evaluator's nominal friction and centre of mass.
        lead = self.ids[self.group_of * variants]
        applied = env.xi[self.ids, 30:33].clone()  # torso centre-of-mass offsets applied at construction
        com = robot.data.body_com_pose_b.torch[:, env.torso_id, :3].clone()
        target = torch.where(self.opening[:, None], com[self.ids] - applied, com[lead])
        robot.set_coms_index(coms=target.unsqueeze(1), body_ids=[env.torso_id], env_ids=self.ids)
        env.xi[self.ids, 30:33] = torch.where(self.opening[:, None], torch.zeros_like(applied), env.xi[lead, 30:33])
        env.xi[self.ids, 0] = torch.where(self.opening, torch.ones_like(env.xi[self.ids, 0]), env.xi[lead, 0])
        env._apply_friction()
        self.delta = torch.zeros(groups * variants, 29, device=dev)

    @torch.no_grad()
    def start_round(self, obs_hist=None):
        """Write the round's anchor states (call after env.step, before the next state read)."""
        env, m, dev = self.env, self.env.motion, self.env.device
        robot = env.robot
        h = self.hazard_source() if self.hazard_source is not None else None
        G, K = self.G, self.K
        # Opening anchors: clip first frames, drawn by first-bin hazard (+ a uniform floor).
        n_clips = len(m.clip_start)
        w = torch.ones(n_clips, device=dev)
        if h is not None:
            first = h[m.frame_bin[m.clip_start]]
            w = first / first.sum().clamp_min(1e-30) + 0.1 / n_clips
        clips = torch.multinomial(w, max(self.n_open, 1), replacement=True)[:self.n_open]
        # Hazard anchors: training environments in hazardous bins (not just reset).
        n_mid = G - self.n_open
        wt = torch.ones(self.n, device=dev)
        if h is not None:
            wt = h[m.frame_bin[env.f[:self.n]]] + 1e-6
        wt = wt * (env.ep_step[:self.n] > 0).float() + 1e-12
        src = torch.multinomial(wt, max(n_mid, 1), replacement=True)[:n_mid]
        gid = self.group_of
        open_rows = self.opening.nonzero().flatten()
        mid_rows = (~self.opening).nonzero().flatten()
        ids_open, ids_mid = self.ids[open_rows], self.ids[mid_rows]
        if len(open_rows):
            f0 = m.clip_start[clips[gid[open_rows]]]
            p, R, v, w_, q, qd = m.ref_state(f0)
            q = torch.clamp(q, env.mdp.kin.q_lo, env.mdp.kin.q_hi)
            quat = mat_to_quat(R)
            pose = torch.cat((p + env.scene.env_origins[ids_open], quat[:, 1:4], quat[:, 0:1]), -1)
            robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids_open)
            robot.write_root_link_velocity_to_sim_index(root_velocity=torch.cat((v, w_), -1), env_ids=ids_open)
            robot.write_joint_position_to_sim_index(position=q, env_ids=ids_open)
            robot.write_joint_velocity_to_sim_index(velocity=qd, env_ids=ids_open)
            robot.set_joint_position_target_index(target=q, env_ids=ids_open)
            env.f[ids_open] = f0
            env.ep_step[ids_open] = 0
            env.a_prev[ids_open] = 0.
            env.xi[ids_open, 1:30] = 0.
        if len(mid_rows):
            s = src[gid[mid_rows] - self.n_open]
            pose = robot.data.root_link_pose_w.torch[s].clone()
            pose[:, :3] += env.scene.env_origins[ids_mid] - env.scene.env_origins[s]
            robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids_mid)
            robot.write_root_link_velocity_to_sim_index(root_velocity=robot.data.root_link_vel_w.torch[s].clone(),
                                                        env_ids=ids_mid)
            robot.write_joint_position_to_sim_index(position=robot.data.joint_pos.torch[s].clone(), env_ids=ids_mid)
            robot.write_joint_velocity_to_sim_index(velocity=robot.data.joint_vel.torch[s].clone(), env_ids=ids_mid)
            env.f[ids_mid] = env.f[s]
            env.a_prev[ids_mid] = env.a_prev[s]
            env.xi[ids_mid, 1:30] = env.xi[s, 1:30]
            env.ep_step[ids_mid] = 0  # a fresh episode: replay histories do not reach back across the anchor jump
        self.delta = self.sigma * torch.randn(G * K, 29, device=dev) * (self.variant_of > 0).float()[:, None]
        self.t = 0

    @torch.no_grad()
    def act(self, obs_hist, goal, mean, a):
        """Search environments act with the deterministic policy plus their offset during the push window."""
        offset = self.delta if self.t < self.T else torch.zeros_like(self.delta)
        a[self.ids] = torch.clamp(mean[self.ids] + offset, -20, 20)

    @torch.no_grad()
    def observe(self, out, obs_hist):
        """Count the round's steps; after the last one, start the next round."""
        self.t += 1
        self.just_ended = self.t >= self.L
        if self.just_ended:
            self.start_round(obs_hist)
