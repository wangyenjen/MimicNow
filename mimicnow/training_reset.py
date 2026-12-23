"""Reset distribution of the training simulators.

Base draws are type-balanced over reference-state clusters (a cluster uniformly, then one of its bins
uniformly); the failure sampler (``failure_segment_reset.FailureSegmentReset``) then replaces a share of them by
review and run-up starts. Training simulators reset through masked writes (``masked_reset``), without host
synchronization; evaluation keeps the indexed reset of ``TrackingSim``.
"""
import torch

from .motion import BIN_FRAMES


def frames_for_bins(motion, bins, device):
    """A uniformly drawn frame of each bin (never a clip's last frame)."""
    start = motion.bin_start[bins]
    end = torch.minimum(start + BIN_FRAMES, motion.clip_end[motion.bin_clip[bins]])
    frames = start + (torch.rand(bins.numel(), device=device) * (end - start).float()).long()
    return frames, bins


def training_sim_class(training_envs):
    """The training simulator class: TrackingSim with the training reset distribution and masked resets (the review
    share of the failure sampler is set by ``FailureSegmentReset.enable_review``)."""
    from .env import TrackingSim
    from .failure_segment_reset import FailureSegmentReset
    from .masked_reset import masked_reset_class

    class TrainingTrackingSim(TrackingSim):
        base_cluster = None  # (offset, size, order) of the reference-state clusters over bins, set by the trainer

        def __init__(self, config, num_envs, motion, mdp, *args, **kwargs):
            self.failure_sampler = FailureSegmentReset(motion, training_envs, config.device)
            super().__init__(config, num_envs, motion, mdp, *args, **kwargs)

        def sample_frames(self, count):
            if self.base_cluster is None:  # the initial reset in TrackingSim.__init__, before the clusters are set
                frames, bins = super().sample_frames(count)
            else:
                offset, size, order = self.base_cluster
                c = torch.randint(len(size), (count,), device=self.device)
                pick = offset[c] + (torch.rand(count, device=self.device) * size[c]).long().clamp_max(size[c] - 1)
                frames, bins = frames_for_bins(self.motion, order[pick], self.device)
            return frames, bins

        def reset(self, env_ids, frames=None):
            # Indexed path: only the initial all-environment reset in TrackingSim.__init__.
            if frames is None and len(env_ids):
                frames, bins = self.sample_frames(len(env_ids))
                frames, _ = self.failure_sampler.mix(frames, bins, env_ids)
            return super().reset(env_ids, frames)

    return masked_reset_class(TrainingTrackingSim)
