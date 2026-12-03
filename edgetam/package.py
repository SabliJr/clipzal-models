"""Packs the checked EdgeTAM models for a release.

Writes to --dist: one zip per Core ML model, the position map, the licences,
SHA256SUMS, and manifest.json (what the app reads to download and verify the
files). Writes the release notes to --notes.
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess

import coremltools as ct
import torch

PARTS = [
    "edgetam_image_encoder",
    "edgetam_prompt_encoder",
    "edgetam_mask_decoder",
    "edgetam_memory_encoder",
    "edgetam_memory_attention",
]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", required=True)
    parser.add_argument("--edgetam-dir", required=True)
    parser.add_argument("--dist", required=True)
    parser.add_argument("--notes", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--edgetam-commit", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    args = parser.parse_args()

    os.makedirs(args.dist, exist_ok=True)
    for part in PARTS:
        # `ditto` is macOS's own zip tool; it keeps the package folder intact.
        subprocess.run(
            ["ditto", "-c", "-k", "--keepParent", f"{part}.mlpackage", os.path.abspath(f"{args.dist}/{part}.mlpackage.zip")],
            cwd=args.models_dir,
            check=True,
        )
    shutil.copy(os.path.join(args.edgetam_dir, "LICENSE"), os.path.join(args.dist, "EdgeTAM-LICENSE.txt"))
    shutil.copy("NOTICE", args.dist)

    files = []
    for name in sorted(os.listdir(args.dist)):
        path = os.path.join(args.dist, name)
        files.append({"name": name, "bytes": os.path.getsize(path), "sha256": sha256(path)})

    manifest = {
        "release": args.release,
        "model": "EdgeTAM",
        "minimum_macos": "13.0",
        "source": {
            "repository": "https://github.com/facebookresearch/EdgeTAM",
            "commit": args.edgetam_commit,
            "checkpoint": "checkpoints/edgetam.pt",
            "checkpoint_sha256": args.checkpoint_sha256,
        },
        "converted_with": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "coremltools": ct.__version__,
            "machine": f"{platform.system()} {platform.mac_ver()[0]} {platform.machine()}",
        },
        "files": files,
    }
    with open(os.path.join(args.dist, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(args.dist, "SHA256SUMS"), "w") as f:
        for item in files + [{"name": "manifest.json", "sha256": sha256(os.path.join(args.dist, "manifest.json"))}]:
            f.write(f"{item['sha256']}  {item['name']}\n")

    rows = "\n".join(f"| `{f['name']}` | {f['bytes'] / 1e6:.1f} MB | `{f['sha256']}` |" for f in files)
    with open(args.notes, "w") as f:
        f.write(
            f"EdgeTAM click-to-cutout and video tracking models for Core ML (macOS 13 or later, "
            f"Intel and Apple Silicon).\n\n"
            f"Made from [EdgeTAM](https://github.com/facebookresearch/EdgeTAM) at commit "
            f"`{args.edgetam_commit}` (checkpoint SHA-256 `{args.checkpoint_sha256}`) with "
            f"torch {torch.__version__} and coremltools {ct.__version__}, and checked against PyTorch "
            f"before publishing: on EdgeTAM's sample photos, and following an object through "
            f"EdgeTAM's bedroom video (see `edgetam/track.py` for how the parts fit together).\n\n"
            f"| File | Size | SHA-256 |\n|---|---|---|\n{rows}\n\n"
            f"Licence: Apache-2.0 (see `EdgeTAM-LICENSE.txt` and `NOTICE`).\n"
        )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
