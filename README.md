# clipzal-models

Ready-to-use AI models for the ClipzalEdits video editor, converted to Apple
**Core ML** so they run on any Mac with **macOS 13 or later**, Intel or Apple
Silicon. Each release holds the model files, their SHA-256 fingerprints and the
licences.

| Release | What it does | Made from | Licence |
|---|---|---|---|
| `edgetam-1` | Click-to-cutout: image encoder, prompt encoder, mask decoder | [EdgeTAM](https://github.com/facebookresearch/EdgeTAM) at commit `7711e01` | Apache-2.0 |

## How the models are made

The conversion runs on GitHub's Apple Silicon machines: **Actions → Convert
EdgeTAM to Core ML → Run workflow**. It:

1. Downloads EdgeTAM at a pinned commit and checks the trained weights'
   SHA-256 fingerprint, so a changed file can't slip in.
2. Converts with `edgetam/export.py` (EdgeTAM's model code and export
   wrappers, targeting macOS 13, full float32 precision), which fixes three
   problems in EdgeTAM's own export: missing colour normalization, a fixed
   4-click prompt that changed cutouts, and a prompt encoder macOS 13 can't
   run. Half precision is not used: its mask decoder fails on Intel GPUs.
3. Checks the result before publishing (`edgetam/check.py`): on EdgeTAM's
   sample photos, the Core ML cutouts must match PyTorch's (overlap of at
   least 95%), and every file must load on macOS 13.
4. Publishes the zipped models, a `manifest.json` with their fingerprints, and
   the licences as a GitHub release.

## Files in an EdgeTAM release

- `edgetam_image_encoder.mlpackage.zip`: turns a 1024×1024 picture into
  features (once per frame).
- `edgetam_prompt_encoder.mlpackage.zip`: turns 1 to 9 clicks into prompts
  (`point_coords` 1×N×2 in the 1024×1024 space, `point_labels` 1×N:
  1 include, 0 exclude, 2 and 3 a box's corners).
- `edgetam_mask_decoder.mlpackage.zip`: turns features and prompts into masks.
- `edgetam_image_pe.f32`: the decoder's fixed position map, 1×256×64×64
  little-endian float32 (otherwise it would need PyTorch to compute).
- `manifest.json`, `SHA256SUMS`: fingerprints of every file.
- `EdgeTAM-LICENSE.txt`, `NOTICE`.

The scripts in this repository are under the Apache License 2.0 (`LICENSE`).
The models keep EdgeTAM's Apache-2.0 licence; see `NOTICE`.
