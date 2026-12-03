"""Checks EdgeTAM's Core ML conversion against PyTorch before it's published.

1. Photos: on EdgeTAM's sample photos, one click is turned into a cutout
   twice, with the original PyTorch model and with the Core ML models. The
   two cutouts must overlap almost completely.
2. Video: an object is followed through the first pictures of EdgeTAM's
   "bedroom" example twice, with PyTorch's video predictor and with the Core
   ML models (track.py, as an app uses them). Each picture's masks must
   overlap closely.

Both run on all of the Mac's processors and on the CPU only. Every Core ML
file must also load on macOS 13.

Usage: python check.py --edgetam-dir DIR --models-dir DIR
"""

import argparse
import os
import shutil
import sys
import tempfile

import coremltools as ct
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import track  # noqa: E402  (this folder's track.py)

# Cutouts must overlap at least this much (intersection over union).
MIN_OVERLAP = 0.95
# Following an object: the average overlap, and the lowest for any picture.
MIN_VIDEO_OVERLAP = 0.95
MIN_PICTURE_OVERLAP = 0.85
# Core ML specification version 7 = iOS 16 / macOS 13.
MAX_SPEC_VERSION = 7
# Photo, and a click in the photo's own pixels (None = the centre).
CASES = [
    ("truck.jpg", (500, 375)),
    ("truck.jpg", None),
    ("cars.jpg", None),
    ("groceries.jpg", None),
]
# The video: its first pictures, and the click on the first (SAM2's own
# example: the child on the left, at pixel 210, 350).
VIDEO = "bedroom"
VIDEO_PICTURES = 40
VIDEO_CLICK = (210, 350)
PARTS = [f"edgetam_{part}" for part in track.PARTS]


def load_pytorch(edgetam_dir):
    sys.path.insert(0, edgetam_dir)
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from sam2.build_sam import _load_checkpoint

    GlobalHydra.instance().clear()
    config_dir = os.path.abspath(os.path.join(edgetam_dir, "sam2", "configs"))
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(config_name="edgetam")
        OmegaConf.resolve(cfg)
        model = instantiate(cfg.model, _recursive_=True)
    _load_checkpoint(model, os.path.join(edgetam_dir, "checkpoints", "edgetam.pt"))
    return model.eval()


def pytorch_mask(predictor, photo, click):
    predictor.set_image(np.asarray(photo))
    masks, scores, _ = predictor.predict(
        point_coords=np.array([click], dtype=np.float32),
        point_labels=np.array([1]),
        multimask_output=True,
    )
    return masks[int(np.argmax(scores))].astype(bool)


def coreml_mask(tracker, photo, click):
    width, height = photo.size
    features = tracker.models["image_encoder"].predict({"image": photo.resize((1024, 1024), Image.BILINEAR)})

    # One click to include (label 1), in the 1024×1024 space: the best of
    # the decoder's three guesses.
    coords = [(click[0] * 1024 / width, click[1] * 1024 / height)]
    out = tracker.decode(features["vision_features"], features, coords, [1])
    mask_index, _ = track.choose(out["masks"][0], out["iou_pred"][0], 1)
    low_res = out["masks"][0, mask_index].astype(np.float32)
    return np.asarray(Image.fromarray(low_res).resize((width, height), Image.BILINEAR)) > 0


def overlap(a, b):
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def pytorch_video_masks(edgetam_dir, folder, click):
    """PyTorch's video predictor following what's under `click` (pixels) on
    the first picture in `folder`: each picture's 256 × 256 mask."""
    import torch
    from hydra import initialize_config_module
    from hydra.core.global_hydra import GlobalHydra
    from sam2.build_sam import build_sam2_video_predictor

    GlobalHydra.instance().clear()
    with initialize_config_module("sam2", version_base="1.2"):
        predictor = build_sam2_video_predictor(
            "configs/edgetam.yaml", os.path.join(edgetam_dir, "checkpoints", "edgetam.pt"), device="cpu")
    state = predictor.init_state(video_path=folder)
    masks = {}
    with torch.inference_mode():
        predictor.add_new_points_or_box(
            state, frame_idx=0, obj_id=1,
            points=np.array([click], np.float32), labels=np.array([1], np.int32))
        for index, _, logits in predictor.propagate_in_video(state):
            low = torch.nn.functional.interpolate(logits, size=(256, 256), mode="bilinear")
            masks[index] = low[0, 0].numpy() > 0
    return [masks[i] for i in sorted(masks)]


def check_video(edgetam_dir, models_dir, failures):
    source = os.path.join(edgetam_dir, "notebooks", "videos", VIDEO)
    names = sorted(os.listdir(source))[:VIDEO_PICTURES]
    with tempfile.TemporaryDirectory() as folder:
        for name in names:
            shutil.copy(os.path.join(source, name), folder)
        reference = pytorch_video_masks(edgetam_dir, folder, VIDEO_CLICK)
        pictures = [Image.open(os.path.join(folder, name)) for name in names]
        width, height = pictures[0].size
        click = (VIDEO_CLICK[0] / width, VIDEO_CLICK[1] / height)
        for units in [ct.ComputeUnit.ALL, ct.ComputeUnit.CPU_ONLY]:
            masks = track.Tracker(models_dir, units).track(pictures, [click])
            overlaps = [overlap(mine > 0, theirs) for mine, theirs in zip(masks, reference)]
            average, lowest = float(np.mean(overlaps)), float(np.min(overlaps))
            ok = average >= MIN_VIDEO_OVERLAP and lowest >= MIN_PICTURE_OVERLAP
            print(f"{units.name:8s} following an object through {len(names)} pictures of {VIDEO}: "
                  f"overlap {average:.4f} on average, {lowest:.4f} at worst "
                  f"(picture {int(np.argmin(overlaps))}) {'ok' if ok else 'TOO DIFFERENT'}")
            if not ok:
                failures.append(f"{units.name} {VIDEO}: overlap {average:.4f} on average, {lowest:.4f} at worst")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--edgetam-dir", required=True)
    parser.add_argument("--models-dir", required=True)
    args = parser.parse_args()

    failures = []

    # Every file must load on macOS 13.
    for part in PARTS:
        path = os.path.join(args.models_dir, f"{part}.mlpackage")
        version = ct.models.MLModel(path, skip_model_load=True).get_spec().specificationVersion
        ok = version <= MAX_SPEC_VERSION
        print(f"{part}: Core ML specification {version} ({'loads on macOS 13' if ok else 'TOO NEW for macOS 13'})")
        if not ok:
            failures.append(f"{part} needs a newer macOS")

    model = load_pytorch(args.edgetam_dir)
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    predictor = SAM2ImagePredictor(model)

    for units in [ct.ComputeUnit.ALL, ct.ComputeUnit.CPU_ONLY]:
        tracker = track.Tracker(args.models_dir, units)
        for name, click in CASES:
            photo = Image.open(os.path.join(args.edgetam_dir, "notebooks", "images", name)).convert("RGB")
            click = click or (photo.size[0] / 2, photo.size[1] / 2)
            reference = pytorch_mask(predictor, photo, click)
            converted = coreml_mask(tracker, photo, click)
            score = overlap(reference, converted)
            ok = score >= MIN_OVERLAP
            print(f"{units.name:8s} {name:14s} click {tuple(round(c) for c in click)}: "
                  f"overlap {score:.4f} {'ok' if ok else 'TOO DIFFERENT'} "
                  f"(PyTorch covers {reference.mean():.1%}, Core ML {converted.mean():.1%})")
            if not ok:
                failures.append(f"{units.name} {name}: overlap {score:.4f}")

    check_video(args.edgetam_dir, args.models_dir, failures)

    if failures:
        print("\nCHECK FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
