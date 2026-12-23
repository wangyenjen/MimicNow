"""Per-sample adjoint clipping between imagination steps (adaptive BPTT truncation).

Backpropagating through a learned world model across contact changes (flips, touch-downs)
makes a few samples' state adjoints explode; after the global gradient clip those samples set
the direction of the whole actor update. At every step boundary this identity function rescales
each sample's adjoint (the gradient w.r.t. everything carried to the next step) to at most
``k`` times the batch median of that step, so an exploding chain is cut down to the size of a
typical one instead of dominating. Batch-relative, so no threshold has to be tuned per task;
fixed shapes and no host reads (CUDA-graph safe).
"""
import torch


class _ClipAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, *xs):
        ctx.k = k
        return tuple(x.view_as(x) for x in xs)

    @staticmethod
    def backward(ctx, *grads):
        B = next(g.shape[0] for g in grads if g is not None)
        sq = sum(g.reshape(B, -1).pow(2).sum(-1) for g in grads if g is not None)
        norm = sq.sqrt()
        limit = ctx.k * norm.median()
        scale = torch.where(norm > limit, limit / norm.clamp_min(1e-30), torch.ones_like(norm))
        return (None, *(None if g is None else g * scale.view((B,) + (1,) * (g.dim() - 1)) for g in grads))


def clip_adjoint(k, *xs):
    """Identity forward; per-sample adjoint norm clipped to k x batch median in backward."""
    return _ClipAdjoint.apply(k, *xs)
