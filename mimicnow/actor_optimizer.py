"""Actor parameter groups (motion encoder at a reduced learning rate) and learning-rate updates."""
import math

import torch


def actor_param_groups(policy, lr, encoder_lr_multiplier):
    """Two parameter groups: the motion encoder at ``lr x encoder_lr_multiplier``, everything else at ``lr``.
    ``lr_scale`` keeps the ratio when ``set_optimizer_lr`` changes the base rate."""
    if not math.isfinite(encoder_lr_multiplier) or encoder_lr_multiplier <= 0:
        raise ValueError('Encoder LR multiplier must be finite and positive')
    encoder = list(policy.enc.parameters())
    ids = {id(p) for p in encoder}
    other = [p for p in policy.parameters() if id(p) not in ids]
    return [{'params': encoder, 'lr': lr * encoder_lr_multiplier, 'lr_scale': encoder_lr_multiplier},
            {'params': other, 'lr': lr, 'lr_scale': 1.}]


def set_optimizer_lr(optimizer, base_lr):
    """Preserve group ratios and existing tensor-LR storage addresses."""
    for group in optimizer.param_groups:
        value = base_lr * group.get('lr_scale', 1.)
        if isinstance(group['lr'], torch.Tensor):
            group['lr'].fill_(value)
        else:
            group['lr'] = value
