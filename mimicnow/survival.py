"""Zero-safe cumulative-product derivative without the native backward's host read."""
import torch


@torch.compile(fullgraph=True)
def _backward(q, alive, grad):
    before = torch.cat((torch.ones_like(alive[:1]), alive[:-1]), 0)
    carry = torch.zeros_like(q[0])
    out = []
    for t in range(q.shape[0] - 1, -1, -1):
        adjoint = grad[t] + carry
        out.append(adjoint * before[t])
        carry = adjoint * q[t]
    return torch.stack(out[::-1])


class _Cumprod(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q):
        alive = torch.cumprod(q, 0)
        ctx.save_for_backward(q, alive)
        return alive

    @staticmethod
    def backward(ctx, grad):
        return _backward(*ctx.saved_tensors, grad)


def cumulative_survival(q):
    return _Cumprod.apply(q)
