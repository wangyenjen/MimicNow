"""Reference action prior: the policy outputs a residual on top of the PD action that tracks the reference
(q_ref - q_0 + rho * kd / kp * qd_ref) / action_scale; all public policy outputs are total actions."""
import torch
from torch import nn


class ReferenceActionPrior(nn.Module):
    def __init__(self, mode="off", rho=0.):
        super().__init__()
        if mode not in ("off", "reference_pd") or rho not in (0., .25, .5):
            raise ValueError("Preregistered modes: off; reference_pd with rho=0, 0.25 or 0.5")
        if mode == "off" and rho != 0:
            raise ValueError("Off mode requires rho=0; rho=0 alone does not disable the prior")
        self.mode, self.rho = mode, rho
        if mode == "reference_pd":
            from .robot import G1_JOINT_NAMES, default_joint_pos_list, action_scale, motor_of, _kp, _kd
            self.register_buffer("default_q", torch.tensor(default_joint_pos_list(), dtype=torch.float32))
            self.register_buffer("alpha", torch.tensor([action_scale(n) for n in G1_JOINT_NAMES], dtype=torch.float32))
            self.register_buffer("kd_over_kp", torch.tensor([_kd(motor_of(n)[2]) / _kp(motor_of(n)[2])
                                                           for n in G1_JOINT_NAMES], dtype=torch.float32))

    def from_reference(self, q, qd):
        return (q.float() - self.default_q + self.rho * self.kd_over_kp * qd.float()) / self.alpha

    def forward(self, residual, raw_goal):
        if self.mode == "off":
            return residual
        # Out-of-place decoding preserves the original raw goal and its normalizer.
        reference_velocity = raw_goal[..., 44:73].float() * 10.
        prior = self.from_reference(raw_goal[..., 15:44], reference_velocity)
        return prior + residual.float()
