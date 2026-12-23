#!/usr/bin/env python3
"""Download the BONES-SEED G1 archive and its metadata at the pinned revision.

    python tools/download_bones_seed.py [--output-dir data/bones_seed]

The dataset (huggingface.co/datasets/bones-studio/seed) is gated: request access, then set HF_TOKEN or log in with
`huggingface-cli login`. Writes g1.tar.gz (23.5 GB), metadata/seed_metadata_v004.parquet, LICENSE.md, README.md and
download.json (sizes and SHA-256 of what was downloaded). The archive is checked against its LFS SHA-256.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

REPO = "bones-studio/seed"
REVISION = "2f59b2077b9da34dd4e43618e705c7cb962c9a66"
FILES = ["g1.tar.gz", "metadata/seed_metadata_v004.parquet", "LICENSE.md", "README.md"]
ARCHIVE_SHA256 = "52580ea8bced72ea9e2ff1e7b68f01c51c7f1099581e9a46b7c87e1dec106d8a"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", default="data/bones_seed")
    args = p.parse_args()
    from huggingface_hub import hf_hub_download
    dest = Path(args.output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    for name in FILES:
        try:
            path = Path(hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION, local_dir=dest,
                                        token=os.environ.get("HF_TOKEN")))
        except Exception as exc:  # the message can contain signed URLs: print only the type and status
            status = getattr(getattr(exc, "response", None), "status_code", None)
            raise SystemExit(f"Download of {name} failed: {type(exc).__name__}, HTTP {status}; "
                             f"check access at https://huggingface.co/datasets/{REPO}") from None
        digest = sha256(path)
        if name == "g1.tar.gz" and digest != ARCHIVE_SHA256:
            raise SystemExit("g1.tar.gz does not match the pinned SHA-256")
        records.append({"file": name, "size_bytes": path.stat().st_size, "sha256": digest})
        print(json.dumps(records[-1]), flush=True)
    (dest / "download.json").write_text(json.dumps({"dataset": REPO, "revision": REVISION, "files": records},
                                                   indent=2) + "\n")


if __name__ == "__main__":
    main()
