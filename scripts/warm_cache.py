#!/usr/bin/env python3
"""Fill the compile caches before the first timed training run.

    python scripts/warm_cache.py [--config configs/mimicnow.yaml] [--cache-dir runs/code_cache] [--seconds 420]

The 900 s budget of scripts/train.py starts at process start and includes compilation: Inductor / Triton kernels,
Warp kernels and CUDA-graph captures. With an empty cache the first run spends about 3 minutes more on it (about
110 s before the first iteration and about 70 s when the actor starts at iteration 250), so it reaches fewer
iterations and fewer world-model exams than later runs. This script runs one throwaway training of ``--seconds``
(long enough to pass the actor start) with the same config and cache directory, then deletes its run directory. Later
``scripts/train.py --cache-dir <same dir>`` runs start warm. Run it once per machine, and again after changing the
code, the config's network shapes, or the Torch / Triton / Warp versions.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(ROOT / "configs/mimicnow.yaml"))
    p.add_argument("--cache-dir", default=str(ROOT / "runs/code_cache"))
    p.add_argument("--seconds", type=float, default=420.,
                   help="Wall-clock length of the throwaway run (must pass the actor start, iteration 250)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    cache = Path(args.cache_dir).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="warm_cache_", dir=cache))
    command = [sys.executable, str(ROOT / "scripts/train.py"), "--config", args.config, "--seed", str(args.seed),
               "--run-dir", str(run_dir / "run"), "--cache-dir", str(cache), "--max-wall-seconds", str(args.seconds)]
    print("warming", cache, "with", " ".join(command), flush=True)
    try:
        result = subprocess.run(command, cwd=ROOT)
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
    if result.returncode:
        raise SystemExit(f"warm-up training failed (return code {result.returncode})")
    print(f"compile caches ready in {cache}", flush=True)


if __name__ == "__main__":
    main()
