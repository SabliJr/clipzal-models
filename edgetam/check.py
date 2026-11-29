"""Checks EdgeTAM's Core ML conversion against PyTorch before it's published.

On EdgeTAM's sample photos, one click is turned into a cutout twice: with the
original PyTorch model and with the converted Core ML models (on all of the
Mac's processors, and on the CPU only). The two cutouts must overlap almost
completely. Every Core ML file must also load on macOS 13.

Also saves the decoder's fixed position map (image_pe), which apps need next
to the Core ML models and would otherwise have to compute with PyTorch.

Usage: python check.py --edgetam-dir DIR --models-dir DIR
"""

import argparse
import os
import sys

import coremltools as ct
import numpy as np
from PIL import Image

# Cutouts must overlap at least this much (intersection over union).
MIN_OVERLAP = 0.95
# Core ML specification version 7 = iOS 16 / macOS 13.
MAX_SPEC_VERSION = 7
# Photo, and a click in the photo's own pixels (None = the centre).
CASES = [
    ("truck.jpg", (500, 375)),
    ("truck.jpg", None),
    ("cars.jpg", None),
    ("groceries.jpg", None),
]
PARTS = ["edgetam_image_encoder", "edgetam_prompt_encoder", "edgetam_mask_decoder"]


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


def coreml_mask(models, image_pe, photo, click):
    encoder, prompt, decoder = models
    width, height = photo.size
    features = encoder.predict({"image": photo.resize((1024, 1024), Image.BILINEAR)})

    # Up to 4 points; unused ones have label -1. Coordinates in the 1024×1024 space.
    coords = np.zeros((1, 4, 2), dtype=np.float32)
    labels = np.full((1, 4), -1, dtype=np.float32)
    coords[0, 0] = [click[0] * 1024 / width, click[1] * 1024 / height]
    labels[0, 0] = 1
    prompts = prompt.predict({
        "point_coords": coords,
        "point_labels": labels,
        "boxes": np.zeros((1, 4), dtype=np.float32),
        "mask_input": np.zeros((1, 1, 256, 256), dtype=np.float32),
    })
    out = decoder.predict({
        "image_embeddings": features["vision_features"],
        "image_pe": image_pe,
        "sparse_prompt_embeddings": prompts["sparse_embeddings"],
        "dense_prompt_embeddings": prompts["dense_embeddings"],
        "high_res_feat_0": features["high_res_feat_0"],
        "high_res_feat_1": features["high_res_feat_1"],
        "multimask_output": np.array([1.0], dtype=np.float32),
    })
    best = int(np.argmax(out["iou_pred"]))
    low_res = out["masks"][0, best].astype(np.float32)
    return np.asarray(Image.fromarray(low_res).resize((width, height), Image.BILINEAR)) > 0


def overlap(a, b):
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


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
    import torch

    with torch.no_grad():
        image_pe = model.sam_prompt_encoder.get_dense_pe().numpy().astype("<f4")
    image_pe.tofile(os.path.join(args.models_dir, "edgetam_image_pe.f32"))
    print(f"Saved the decoder's position map: shape {image_pe.shape}")

    for units in [ct.ComputeUnit.ALL, ct.ComputeUnit.CPU_ONLY]:
        models = [
            ct.models.MLModel(os.path.join(args.models_dir, f"{part}.mlpackage"), compute_units=units)
            for part in PARTS
        ]
        for name, click in CASES:
            photo = Image.open(os.path.join(args.edgetam_dir, "notebooks", "images", name)).convert("RGB")
            click = click or (photo.size[0] / 2, photo.size[1] / 2)
            reference = pytorch_mask(predictor, photo, click)
            converted = coreml_mask(models, image_pe, photo, click)
            score = overlap(reference, converted)
            ok = score >= MIN_OVERLAP
            print(f"{units.name:8s} {name:14s} click {tuple(round(c) for c in click)}: "
                  f"overlap {score:.4f} {'ok' if ok else 'TOO DIFFERENT'} "
                  f"(PyTorch covers {reference.mean():.1%}, Core ML {converted.mean():.1%})")
            if not ok:
                failures.append(f"{units.name} {name}: overlap {score:.4f}")

    if failures:
        print("\nCHECK FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
