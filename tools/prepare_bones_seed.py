#!/usr/bin/env python3
"""Convert BONES-SEED G1 clips into the motion store the method reads.

    python tools/prepare_bones_seed.py [--data-dir data/bones_seed] [--output-dir data/bones_seed/g1_50hz]
                                       [--clip-list FILE | --clip-indices FILE]

Input: g1.tar.gz and metadata/seed_metadata_v004.parquet from tools/download_bones_seed.py. Without --clip-list every
clip of the metadata is converted (142,220, mirrors included); with it, only the clips the file lists, one per line,
either as an archive path (g1/csv/<date>/<name>.csv) or as seed_<date>__<name>. A selection can also be given
without names, by clip number: the 142,220 metadata clips sorted by archive path are numbered 0..142219.
--clip-indices takes one number per line. Lines starting with # are comments; a line "# catalog-sha256 <hex>" is
checked against the SHA-256 of the sorted path list (one per line, newline-terminated), so a selection made on
another metadata version is refused. Output:
  states.npy    float32 (frames, 76): pelvis position 3, rotation matrix 9 (row-major), world linear and angular
                velocity 3 + 3, joint positions 29, joint velocities 29, every clip at 50 Hz, clips back to back
  library.json  the clips in store order (name, archive path, source and 50 Hz frame counts, first and last row,
                SHA-256 of the CSV) and the store's SHA-256
Clips are stored in the order of their archive path. Conversion of one clip (CSV in cm and degrees at 120 Hz, root
rotation as extrinsic xyz Euler angles): metres, radians, wxyz quaternion; resampled to 50 Hz by linear
interpolation of positions and joints and SLERP of the root rotation; velocities by central differences (one-sided
at the ends). No clip is filtered or changed otherwise. `--limit N` converts only the first N clips (a prefix of the
full store, for checks).
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE_FPS = 120.0
CONTROL_DT = 0.02
STATE_WIDTH = 76


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def catalog_sha256(catalog):
    return hashlib.sha256("".join(f"{x}\n" for x in catalog).encode()).hexdigest()


def select_by_number(path, catalog):
    """Clips chosen by number in the sorted catalog."""
    body = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("#"):
            key = line[1:].split()
            if len(key) == 2 and key[0] == "catalog-sha256" and key[1] != catalog_sha256(catalog):
                raise ValueError(f"{path} was made for another metadata version (catalog-sha256 differs)")
        elif line:
            body.append(line)
    index = [int(x) for x in body]
    if len(set(index)) != len(index):
        raise ValueError("Duplicate numbers in the clip indices")
    if index and (min(index) < 0 or max(index) >= len(catalog)):
        raise ValueError(f"Clip numbers must lie in 0..{len(catalog) - 1}")
    return [catalog[i] for i in index]


def decode_csv(payload, joint_names):
    """CSV bytes -> (root position [m], root quaternion wxyz, joint angles [rad]) as float32 tensors."""
    import numpy as np
    import pandas as pd
    import torch
    from scipy.spatial.transform import Rotation
    data = pd.read_csv(io.BytesIO(payload))
    root = ["Frame"] + ["root_translate" + x for x in "XYZ"] + ["root_rotate" + x for x in "XYZ"]
    joints = [name + "_dof" for name in joint_names]
    if set(data.columns) != set(root + joints) or len(data.columns) != 36:
        raise ValueError("Unexpected BONES-SEED columns")
    if len(data) < 2 or not np.isfinite(data.to_numpy()).all():
        raise ValueError("Nonfinite or too-short motion")
    if not np.array_equal(data.Frame.to_numpy(), np.arange(len(data))):
        raise ValueError("Non-contiguous source frames")
    p = data[root[1:4]].to_numpy(dtype=np.float32) / np.float32(100.)
    quat = Rotation.from_euler("xyz", data[root[4:7]].to_numpy(dtype=np.float64),
                               degrees=True).as_quat().astype(np.float32)[:, [3, 0, 1, 2]]
    q = np.deg2rad(data[joints].to_numpy(dtype=np.float64)).astype(np.float32)
    return tuple(torch.from_numpy(x.copy()) for x in (p, quat, q))


def gradient(x, dt):
    import torch
    g = torch.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g


def resample_state(p, quat, q, source_fps):
    """Source-rate clip -> (frames, 76) float32 rows at 50 Hz."""
    import numpy as np
    import torch
    from mimicnow.rotations import quat_slerp, quat_to_mat, so3_log
    n = int(np.floor(((len(p) - 1) / source_fps) / CONTROL_DT)) + 1
    if n < 2:
        raise ValueError("Motion shorter than two control frames")
    t = torch.arange(n, dtype=torch.float32) * CONTROL_DT * source_fps
    i = t.floor().long().clamp(max=len(p) - 2)
    a = (t - i.float()).clamp(0, 1)
    p = p[i] * (1 - a[:, None]) + p[i + 1] * a[:, None]
    q = q[i] * (1 - a[:, None]) + q[i + 1] * a[:, None]
    R = quat_to_mat(quat_slerp(quat[i], quat[i + 1], a))
    v, qd = gradient(p, CONTROL_DT), gradient(q, CONTROL_DT)
    w = torch.zeros_like(p)
    w[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)
    w[0] = so3_log(R[1] @ R[0].T) / CONTROL_DT
    w[-1] = so3_log(R[-1] @ R[-2].T) / CONTROL_DT
    return torch.cat((p, R.flatten(1), v, w, q, qd), -1).numpy()


def init_worker():
    import torch
    torch.set_num_threads(1)


def convert(payload, clip, output):
    import numpy as np
    from mimicnow.robot import G1_JOINT_NAMES
    decoded = decode_csv(payload, G1_JOINT_NAMES)
    if len(decoded[0]) != clip["source_frames"]:
        raise ValueError("Metadata frame count differs from the CSV: " + clip["filename"])
    x = resample_state(*decoded, SOURCE_FPS)
    if len(x) != clip["resampled_frames"]:
        raise ValueError("Unexpected resampled length: " + clip["filename"])
    states = np.load(output, mmap_mode="r+")
    states[clip["start"]:clip["end_inclusive"] + 1] = x
    states.flush()
    return clip | {"sha256": hashlib.sha256(payload).hexdigest()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(ROOT / "data/bones_seed"))
    pick = p.add_mutually_exclusive_group()
    pick.add_argument("--clip-list", help="Convert only the clips named in this file (default: every clip)")
    pick.add_argument("--clip-indices", help="Convert only the clips numbered in this file (sorted-path numbering)")
    p.add_argument("--output-dir", default=str(ROOT / "data/bones_seed/g1_50hz"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, help="Convert only the first N clips of the store (checks)")
    args = p.parse_args()
    import numpy as np
    import pyarrow.parquet as pq
    data, out = Path(args.data_dir), Path(args.output_dir)
    if (out / "library.json").exists() or (out / "states.npy").exists():
        p.error(f"{out} already holds a store; use a new output directory")
    archive = data / "g1.tar.gz"
    rows = pq.read_table(data / "metadata/seed_metadata_v004.parquet",
                         columns=["move_g1_path", "move_duration_frames"]).to_pylist()
    source_frames = {r["move_g1_path"]: int(r["move_duration_frames"]) for r in rows}
    catalog = sorted(source_frames)
    if args.clip_indices:
        paths = select_by_number(Path(args.clip_indices), catalog)
    elif args.clip_list is None:
        paths = list(source_frames)
    else:
        listed = [n.strip() for n in Path(args.clip_list).read_text().splitlines() if n.strip()]
        if len(set(listed)) != len(listed):
            raise ValueError("Duplicate names in the clip list")
        paths = []
        for entry in listed:
            if entry.startswith("g1/csv/"):
                paths.append(entry)
            else:  # seed_<date>__<name> -> g1/csv/<date>/<name>.csv
                date, name = entry.removeprefix("seed_").split("__", 1)
                paths.append(f"g1/csv/{date}/{name}.csv")
    missing = [x for x in paths if x not in source_frames]
    if missing:
        raise ValueError(f"Listed clips not in the metadata: {missing[:5]}")
    paths = sorted(paths)[:args.limit]
    clips, offset = {}, 0
    for path in paths:
        frames = source_frames[path]
        n = int(np.floor(((frames - 1) / SOURCE_FPS) / CONTROL_DT)) + 1
        clips[path] = {"name": Path(path).stem, "filename": path, "source_frames": frames, "resampled_frames": n,
                       "start": offset, "end_inclusive": offset + n - 1}
        offset += n
    out.mkdir(parents=True, exist_ok=True)
    packed = out / "states.npy"
    x = np.lib.format.open_memmap(packed, mode="w+", dtype=np.float32, shape=(offset, STATE_WIDTH))
    x.flush()
    del x
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    print(json.dumps({"clips": len(clips), "frames": offset, "bytes": offset * STATE_WIDTH * 4}), flush=True)
    done, pending = {}, set()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool, tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = member.name.removeprefix("./")
            if name not in clips:
                continue
            if not member.isfile() or name in done:
                raise ValueError("Invalid or duplicate archive member: " + name)
            pending.add(pool.submit(convert, tar.extractfile(member).read(), clips[name], str(packed)))
            done[name] = None
            if len(pending) >= 3 * args.workers:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    record = future.result()
                    done[record["filename"]] = record
            if len(done) == len(clips):
                break
        for future in pending:
            record = future.result()
            done[record["filename"]] = record
    if set(done) != set(clips):
        raise ValueError("Archive misses listed clips")
    library = {"dataset": "bones-studio/seed", "revision": "2f59b2077b9da34dd4e43618e705c7cb962c9a66",
               "source_fps": SOURCE_FPS, "control_fps": 50, "num_frames": offset, "motion_count": len(clips),
               "state_width": STATE_WIDTH, "dtype": "float32", "raw_archive_sha256": sha256(archive),
               "states_sha256": sha256(packed), "motions": [done[path] for path in paths]}
    (out / "library.json").write_text(json.dumps(library, indent=2) + "\n")
    print(json.dumps({k: v for k, v in library.items() if k != "motions"}), flush=True)


if __name__ == "__main__":
    main()
