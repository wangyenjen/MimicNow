"""Exponential moving average of the policy weights: the hand-in policy."""
import copy

import torch


class PolicyAverage:
    """EMA of ``policy``'s parameters with per-update ``decay``; before ``start_seconds`` of process time the average
    copies the live policy. Normalizers and other buffers are not averaged: ``inference_policy`` copies the live ones."""

    def __init__(self, policy, decay, start_seconds):
        if not 0 <= decay < 1 or start_seconds < 0:
            raise ValueError("Policy average needs decay in [0, 1) and a nonnegative start time")
        self.module = copy.deepcopy(policy).requires_grad_(False)
        self.decay, self.start_seconds = decay, start_seconds
        self.updates, self.averaged_updates = 0, 0
        self.parameters = list(self.module.parameters())

    @torch.no_grad()
    def update_gated(self, policy, cumulative_process_seconds, finite):
        """Device-gated update: a skipped (nonfinite) actor step leaves the average unchanged.

        Host counters count attempts, since reading ``finite`` would synchronize."""
        copy_live = self.updates == 0 or cumulative_process_seconds < self.start_seconds
        weight = finite.float() * (1. if copy_live else 1 - self.decay)
        for average, source in zip(self.parameters, policy.parameters()):
            average.lerp_(source, weight)
        self.averaged_updates += 0 if copy_live else 1
        self.updates += 1

    @torch.no_grad()
    def inference_policy(self, policy):
        """The averaged policy with the live policy's buffers (input normalizers, static joint buffers)."""
        buffers = dict(policy.named_buffers())
        for name, value in self.module.named_buffers():
            value.copy_(buffers[name])
        return self.module
