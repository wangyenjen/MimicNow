"""Forward-only fusion of the existing training MDP; actor/evaluator stay separate."""
import torch
from torch.utils._pytree import tree_flatten, tree_map


class _Graphed:
    """Replay one compiled forward head from a manually captured CUDA graph.

    The simulator heads always run at the full fixed environment count. Compiled
    but uncaptured, they spend milliseconds of host time per vector step launching
    hundreds of tiny Triton kernels while the GPU idles. Tensor arguments are
    copied into static buffers; resident motion/robot constants are read in place.
    Outputs are cloned so callers own them across subsequent replays. The heads
    draw no random numbers, so capture leaves RNG streams untouched.
    """

    def __init__(self, fn):
        self.compiled = torch.compile(fn)
        self.graph = None

    @torch.no_grad()
    def __call__(self, *args, **kwargs):
        if self.graph is None:
            self.args = tree_map(lambda x: x.clone() if isinstance(x, torch.Tensor) else x, (args, kwargs))
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.compiled(*self.args[0], **self.args[1])
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.outputs = self.compiled(*self.args[0], **self.args[1])
            torch.cuda.current_stream().wait_stream(stream)
        for dst, src in zip(tree_flatten(self.args)[0], tree_flatten((args, kwargs))[0]):
            if isinstance(dst, torch.Tensor):
                dst.copy_(src)
            elif dst != src:
                raise ValueError("Captured collection head received a different static argument")
        self.graph.replay()
        return tree_map(lambda x: x.clone() if isinstance(x, torch.Tensor) else x, self.outputs)


def compile_collection(mdp, goal_frames):
    """Compile the collector's observation/reward/termination heads and replay them from CUDA graphs."""

    def observe(state, previous_action, context, frame):
        return mdp.obs(state, previous_action, context, frame), mdp.motion.goal(frame, goal_frames)

    observe_c = _Graphed(observe)
    mdp.reward = _Graphed(mdp.reward)
    mdp.termination = _Graphed(mdp.termination)
    return observe_c
