#!/usr/bin/env python3
"""Clip categories of the motion store (the adaptive actor-replay taxonomy).

    python tools/prepare_curricula.py [--motion-dir data/bones_seed/g1_50hz] [--out-dir configs/curricula]

Writes bones_seed_categories.json: each clip's group (author package / category) and family (author content
name without the mirror suffix _M), joined from the BONES-SEED metadata by file name. `motion_names_sha256` ties it to
the store's clip order (training checks it); `library_sha256` is the SHA-256 of the store's library.json.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN_FRAMES = 50


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def names_digest(names):
    return hashlib.sha256(json.dumps(list(names), separators=(",", ":")).encode()).hexdigest()


def categories(names, rows, library_sha256, metadata_sha256):
    by = {r["filename"]: r for r in rows}
    if len(by) != len(rows) or any(n not in by for n in names):
        raise ValueError("Metadata file names do not match the clips one to one")
    labels = sorted({(by[n]["package"], by[n]["category"]) for n in names})
    group_index = {x: i for i, x in enumerate(labels)}
    families = sorted({(group_index[(by[n]["package"], by[n]["category"])], str(by[n]["content_name"]).removesuffix("_M"))
                       for n in names})
    family_index = {x: i for i, x in enumerate(families)}
    group_ids = [group_index[(by[n]["package"], by[n]["category"])] for n in names]
    family_ids = [family_index[(g, str(by[n]["content_name"]).removesuffix("_M"))] for g, n in zip(group_ids, names)]
    return {"format": "bones_categories_v1", "library_sha256": library_sha256, "metadata_sha256": metadata_sha256,
            "motion_names_sha256": names_digest(names), "motion_count": len(names),
            "join_key": "filename (not move_name)", "policy_scores_used": False,
            "groups": [{"id": i, "package": p, "category": c} for i, (p, c) in enumerate(labels)],
            "families": [{"id": i, "group_id": g, "content_name": n} for i, (g, n) in enumerate(families)],
            "clip_group_ids": group_ids, "clip_family_ids": family_ids,
            "family_preprocessing": "Author content_name, remove terminal _M only; package/category are retained. "
                                    "No hand-written name-prefix taxonomy."}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--motion-dir", default=str(ROOT / "data/bones_seed/g1_50hz"))
    p.add_argument("--metadata", default=str(ROOT / "data/bones_seed/metadata/seed_metadata_v004.parquet"))
    p.add_argument("--out-dir", default=str(ROOT / "configs/curricula"))
    args = p.parse_args()
    import pyarrow.parquet as pq
    motion_dir, out = Path(args.motion_dir), Path(args.out_dir)
    library_bytes = (motion_dir / "library.json").read_bytes()
    library = json.loads(library_bytes)
    out.mkdir(parents=True, exist_ok=True)
    rows = pq.read_table(args.metadata, columns=["filename", "package", "category", "content_name"]).to_pylist()
    taxonomy = categories([m["name"] for m in library["motions"]], rows, hashlib.sha256(library_bytes).hexdigest(), sha256_file(args.metadata))
    (out / "bones_seed_categories.json").write_text(json.dumps(taxonomy, indent=2) + "\n")
    print("bones_seed_categories.json", sha256_file(out / "bones_seed_categories.json"), flush=True)


if __name__ == "__main__":
    main()
