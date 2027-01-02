"""Long-term memory of imagination starts, one slot per clip.

The replay buffer holds only the last ~50 s of simulation, so actor gradients cover the clips simulated recently and
a learned clip can drift while it is not resampled. Every accepted replay start overwrites its clip's slot (start
state plus observation history); the last ``share`` of each actor batch is then drawn uniformly over clips from the
filled slots, so every clip seen so far keeps receiving imagined practice. Fixed shapes and no host reads; an empty
slot keeps the replay start.
"""
import torch

KEYS = ("s", "a_prev", "xi", "f")


class StartMemory:
    def __init__(self, motion, share, device):
        self.motion, self.share, self.device = motion, share, device
        self.n_clips = len(motion.clip_start)
        self.start, self.history = None, None  # allocated on the first write (shapes from replay)
        self.filled = torch.zeros(self.n_clips + 1, dtype=torch.bool, device=device)

    def _allocate(self, start, history):
        # One extra scratch row (index n_clips) absorbs writes of invalid starts.
        rows = self.n_clips + 1
        self.start = {k: torch.zeros((rows,) + v.shape[1:], dtype=v.dtype, device=self.device) for k, v in start.items()}
        self.history = {k: torch.zeros((rows,) + v.shape[1:], dtype=v.dtype, device=self.device) for k, v in history.items()}
        self.filled = torch.zeros(rows, dtype=torch.bool, device=self.device)
        self._winner = torch.empty(rows, dtype=torch.long, device=self.device)

    @torch.no_grad()
    def write(self, start, history, valid):
        """Store the last valid start per clip, keeping all its fields and history together."""
        if self.start is None:
            self._allocate(start, history)
        slot = self.motion.clip_id[start["f"]].long()
        slot.masked_fill_(~valid, self.n_clips)
        # Duplicate CUDA index_copy_ destinations can pick different winners for each field.
        rows = torch.arange(len(slot), device=self.device)
        self._winner.scatter_reduce_(0, slot, rows, reduce="amax", include_self=False)
        slot.masked_fill_(rows != self._winner.index_select(0, slot), self.n_clips)
        for dst, src in ((self.start, start), (self.history, history)):
            for k in KEYS:
                dst[k].index_copy_(0, slot, src[k])
        self.filled.index_fill_(0, slot, True)

    @torch.no_grad()
    def replace(self, start, history):
        """Overwrite the last share of the batch with uniformly drawn clips' remembered starts."""
        if self.start is None:
            return start, history
        B = len(start["f"])
        n = int(B * self.share)
        clips = torch.randint(0, self.n_clips, (n,), device=self.device)
        use = self.filled[clips]  # never the scratch row: clips < n_clips
        for dst, mem in ((start, self.start), (history, self.history)):
            for k in KEYS:
                src = mem[k].index_select(0, clips)
                mask = use.view((n,) + (1,) * (src.dim() - 1))
                tail = dst[k][B - n:]
                torch.where(mask, src, tail, out=tail)
        return start, history
