# MimicNow: Full-Coverage, Large-Scale Motion Tracking in Minutes via World-Model Curricula

[Project page](https://mimicnow.github.io) · [Paper](https://arxiv.org/abs/2612.39768)

One motion-tracking policy for all 129,514 BONES-SEED clips on a 29-DoF Unitree G1, trained in 15 minutes on one
RTX 5090 (900 s from process start to the final checkpoint, compilation included), with self-collisions simulated in
training and evaluation. The method is described in the paper.

## Setup

```bash
tools/setup_env.sh        # Isaac Lab (Newton backend) + requirements.lock.txt in .venv
```

Requires Python 3.12 with its headers and a C compiler (kernels are compiled at start-up).

Data: BONES-SEED is gated on Hugging Face; set `HF_TOKEN`.

```bash
.venv/bin/python tools/download_bones_seed.py
.venv/bin/python tools/prepare_bones_seed.py --workers 8 --clip-indices configs/bones_seed_paper_129514_indices.txt
.venv/bin/python tools/prepare_curricula.py
```

This prepares the 129,514-clip subset of BONES-SEED (mirrors included) that the paper uses, given by clip numbers in
`configs/bones_seed_paper_129514_indices.txt`. Without `--clip-indices`, all 142,220 clips are prepared. See
`tools/README.md` for details.

## Train

```bash
.venv/bin/python scripts/warm_cache.py --cache-dir runs/code_cache     # once per machine, about 8 minutes
.venv/bin/python scripts/train.py --config configs/mimicnow.yaml --seed 0 --run-dir runs/seed0 \
    --cache-dir runs/code_cache --evaluate
```

The 900 s budget (`--max-wall-seconds`) includes compilation, so warm the cache first; the reported runs did. The
policy is written to `runs/seed0/final.pt`.

## Evaluate

```bash
.venv/bin/python scripts/evaluate.py --checkpoint checkpoints/mimicnow_seed0.pt --output runs/eval_seed0.json
```

Every clip is played once from its first frame; a clip fails when the pelvis height error exceeds 0.25 m or the tilt
error exceeds 0.8. About 5 minutes on an RTX 5090.

## Results

`checkpoints/mimicnow_seed{0..9}.pt` are the 10 reported training runs (one per seed, 15 minutes each, the EMA
policy). Evaluated with `scripts/evaluate.py` on the 129,514-clip store prepared as above:

| seed | failed / 129,514 | normalized return |
|---|---|---|
| 0 | 0 | 0.9546 |
| 1 | 0 | 0.9540 |
| 2 | 0 | 0.9522 |
| 3 | 0 | 0.9544 |
| 4 | 0 | 0.9525 |
| 5 | 0 | 0.9532 |
| 6 | 0 | 0.9524 |
| 7 | 0 | 0.9542 |
| 8 | 0 | 0.9538 |
| 9 | 0 | 0.9535 |

0 failed clips in every run; normalized return 0.9535 ± 0.0009 (mean ± sample SD over the 10 seeds).

**Reproducibility.** Due to GPU nondeterminism and wall-clock-based training schedules, results may vary slightly
across runs.

## Citation

```bibtex
@misc{wang2026mimicnow,
  title={MimicNow: Full-Coverage, Large-Scale Motion Tracking in Minutes via World-Model Curricula},
  author={Yen-Jen Wang and Shuying Deng and Haozhe Jiang and S. Shankar Sastry and Haozhi Qi and Pieter Abbeel},
  year={2026},
  eprint={2612.39768},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.39768},
}
```

## Acknowledgements and license

Training data includes [Motion Data by Bones Studio](https://bones.studio/). BONES-SEED is not included; its use is
subject to the BONES Motion Capture Dataset License Agreement.

We thank Qiayuan Liao for providing the 129,514-clip BONES-SEED subset used in SuperMimic, which we release as clip
numbers in `configs/bones_seed_paper_129514_indices.txt`. We thank Nico Bohlinger for suggesting how to release this
subset.

The code is released under the [Apache License 2.0](LICENSE). The Unitree G1 model in `data/g1_description/` and
`data/g1_usd/` is Unitree Robotics' `g1_29dof_rev_1_0` from [unitree_ros](https://github.com/unitreerobotics/unitree_ros),
under the BSD 3-Clause License ([data/g1_description/LICENSE](data/g1_description/LICENSE)).
