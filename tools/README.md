# Data preparation

Everything the method reads besides the code: the BONES-SEED motion store, the clip taxonomy and the robot assets.

## BONES-SEED motion store

```bash
python tools/download_bones_seed.py            # data/bones_seed/{g1.tar.gz, metadata/seed_metadata_v004.parquet}
python tools/prepare_bones_seed.py --workers 8 --clip-indices configs/bones_seed_paper_129514_indices.txt
                                               # data/bones_seed/g1_50hz/{states.npy, library.json}
python tools/prepare_curricula.py              # configs/curricula/*.json
```

1. `download_bones_seed.py` fetches the G1 archive (23.5 GB) and the author metadata of
   [bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed) at a pinned revision. The dataset is gated:
   request access, then set `HF_TOKEN` (or `huggingface-cli login`).
2. `prepare_bones_seed.py` converts BONES-SEED G1 clips to 50 Hz states (76 float32 per frame), in the order of
   their archive paths. By default it converts every clip (142,220, mirrored clips included). `--clip-indices FILE`
   converts only the clips whose numbers the file lists, one per line, where the clips sorted by archive path
   (`move_g1_path` in the metadata) are numbered 0..142219. The file's `# catalog-sha256` line must match the
   SHA-256 of that sorted path list, so numbers made for another metadata version are refused. `--clip-list FILE`
   selects clips by name instead. See the script's docstring for the conversion.
3. `prepare_curricula.py` writes `configs/curricula/bones_seed_categories.json` (author package/category groups
   and content-name families per clip, from the metadata), the taxonomy of the adaptive actor replay. It is tied to
   the store's clip order: rerun it after preparing a different store.

The paper's results use a 129,514-clip subset of BONES-SEED (mirrored clips included):
`configs/bones_seed_paper_129514_indices.txt`. The released checkpoints and the reported numbers are for a store
prepared with this file.

## Robot assets (committed under `data/`)

| Path | Read by |
|---|---|
| `data/g1_usd/g1_29dof/` (USD of the G1, MuJoCo physics variant) | simulator (`mimicnow/robot.py`) in training and evaluation |
| `data/g1_description/g1_29dof.xml` + `meshes/` (MJCF) | forward kinematics and joint limits (`mimicnow/kinematics.py`) |
| `data/g1_description/leg_gap_net.pt` | P_init (`mimicnow/start_state.py`), leg clearance cost (`mimicnow/self_collision.py`) |
| `data/g1_description/body_gap_net.pt` | body-pair clearance cost (`mimicnow/self_collision.py`) |
| `data/g1_description/collision_pairs.json` | the body pairs the simulator lets collide (`tools/fit_body_gaps.py`) |

The G1 model is Unitree's `g1_29dof_rev_1_0` URDF with its meshes (BSD-3-Clause; `data/g1_description/`, as
distributed in `robot_description/g1` of the Hugging Face dataset `lvhaidong/LAFAN1_Retargeting_Dataset`), compiled by
MuJoCo to the MJCF with every link kept as its own body and a free-floating pelvis, then converted to USD with the
Isaac Sim MJCF importer.
The gap networks are small MLPs fitted to the minimum distance between the collision geometry of body pairs as a
function of the joint angles. The converted model and the fitted networks are committed; the MJCF-to-USD conversion is
not part of this repository. To refit the networks (CPU labelling with MuJoCo's `mj_geomDistance`, then a short fit;
the scripts' docstrings give the samples, network and loss):

```bash
.venv/bin/python tools/fit_leg_gap.py   --out runs/gap_nets/leg_gap_net.pt    # CPU labelling (--workers, default 12)
.venv/bin/python tools/fit_body_gaps.py --out runs/gap_nets/body_gap_net.pt   # CPU labelling (default 22 workers), fit on the GPU if present
```

Both read poses from the prepared motion store (`--motion-dir`). The committed networks were made with the defaults;
copy a refitted file over the committed one to use it.
