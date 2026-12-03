# clipzal-models

Ready-to-use AI models for the ClipzalEdits video editor, converted to Apple
**Core ML** so they run on any Mac with **macOS 13 or later**, Intel or Apple
Silicon. Each release holds the model files, their SHA-256 fingerprints and the
licences.

| Release | What it does | Made from | Licence |
|---|---|---|---|
| `edgetam-2` | Click-to-cutout and following the object through a video: image encoder, prompt encoder, mask decoder (all four outputs, object score, object pointers), memory encoder, memory attention | [EdgeTAM](https://github.com/facebookresearch/EdgeTAM) at commit `7711e01` | Apache-2.0 |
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
   least 95%); following a child through the first 40 pictures of EdgeTAM's
   `bedroom` video, the Core ML masks must match PyTorch's video predictor
   (95% on average, 85% for every picture); and every file must load on
   macOS 13.
4. Publishes the zipped models, a `manifest.json` with their fingerprints, and
   the licences as a GitHub release.

## Files in `edgetam-2`

`edgetam/track.py` shows how they fit together to follow an object through
a video (the same steps as SAM2's video predictor).

- `edgetam_image_encoder.mlpackage.zip`: turns a 1024×1024 picture into
  features (once per frame).
- `edgetam_prompt_encoder.mlpackage.zip`: turns 1 to 9 clicks into prompts
  (`point_coords` 1×N×2 in the 1024×1024 space, `point_labels` 1×N:
  1 include, 0 exclude, 2 and 3 a box's corners, -1 none).
- `edgetam_mask_decoder.mlpackage.zip`: turns features and prompts into four
  masks (`masks` 1×4×256×256 scores: 0 is the one answer for a box or
  several clicks, 1 to 3 are guesses for a single click) with `iou_pred`,
  `object_score` (above 0: the object is in the picture) and
  `object_pointers` (1×4×256, one per mask, for the memory).
- `edgetam_memory_encoder.mlpackage.zip`: turns a picture's features and its
  mask into its memory (1×512×64).
- `edgetam_memory_attention.mlpackage.zip`: conditions a new picture's
  features on up to 7 memories (slot 0: the clicked picture; slot k: k
  pictures before) and 16 object pointers (the same order), each slot marked
  used or empty; its output goes to the mask decoder.
- `manifest.json`, `SHA256SUMS`: fingerprints of every file.
- `EdgeTAM-LICENSE.txt`, `NOTICE`.

`edgetam-1` had the first three (with a decoder giving only the three
guesses) and `edgetam_image_pe.f32`, the decoder's position map, which
`edgetam-2`'s decoder has built in.

The scripts in this repository are under the Apache License 2.0 (`LICENSE`).
The models keep EdgeTAM's Apache-2.0 licence; see `NOTICE`.
