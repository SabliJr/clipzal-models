"""Exports EdgeTAM to Core ML for macOS 13.

Five parts: the image encoder, the prompt encoder and the mask decoder make
a cutout from clicks; the memory encoder and the memory attention follow it
through a video (memory.py has them, track.py shows how they fit together).

Uses EdgeTAM's own model code and its export wrapper for the image encoder
(coreml/export_to_coreml.py), with three fixes measured against PyTorch on
this repo's check photos:

1. The image encoder normalizes colours (ImageNet mean and spread) the way
   EdgeTAM's PyTorch predictor does. EdgeTAM's export leaves this out, which
   changed cutouts by up to 10%.
2. The prompt encoder takes exactly the clicks you make (1 to 9). EdgeTAM's
   export always uses 4 slots with unused ones marked "not a point"; the
   extra slots made EdgeTAM pick a different cutout (overlap 0.15 on one
   photo). It is also written with multiplications and additions only:
   EdgeTAM's masked assignments become operations (non_zero, scatter_nd)
   that macOS 13 can't run ("Error computing NN outputs").
3. A choice of float32 or float16 precision (EdgeTAM's export uses
   coremltools' default, float16).

Usage (from the EdgeTAM folder):
  python export.py --sam2_cfg sam2/configs/edgetam.yaml \
      --sam2_checkpoint checkpoints/edgetam.pt --output_dir DIR \
      [--precision float32|float16]
"""

import argparse
import importlib.util
import math
import os
import sys

import coremltools as ct
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memory  # noqa: E402  (this folder's memory.py)

# Every part, in the order exported.
PARTS = ["image_encoder", "prompt_encoder", "mask_decoder", "memory_encoder", "memory_attention"]
# The rewritten prompt encoder must match EdgeTAM's this closely.
MAX_DIFFERENCE = 1e-4
# Most clicks per prompt. SAM2 adds one padding point, and the decoder
# accepts up to 10 prompt tokens.
MAX_CLICKS = 9
# What EdgeTAM's PyTorch predictor normalizes colours with.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
PRECISION = {"float32": ct.precision.FLOAT32, "float16": ct.precision.FLOAT16}


def load_edgetam_export():
    """EdgeTAM's coreml/export_to_coreml.py, as a module."""
    sys.path.insert(0, os.getcwd())
    spec = importlib.util.spec_from_file_location("edgetam_export", "coreml/export_to_coreml.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NormalizedImageEncoder(torch.nn.Module):
    """EdgeTAM's image encoder wrapper, with colour normalization first.
    Takes RGB in 0..1 (Core ML scales 0..255 pixels by 1/255)."""

    def __init__(self, edgetam_encoder):
        super().__init__()
        self.encoder = edgetam_encoder
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, image):
        return self.encoder((image - self.mean) / self.std)


class ArithmeticPromptEncoder(torch.nn.Module):
    """SAM2's prompt encoder for clicks with no mask, written with
    multiplications and additions. Labels: 1 = include, 0 = exclude,
    2 and 3 = a box's top-left and bottom-right corners."""

    def __init__(self, prompt_encoder):
        super().__init__()
        height, width = prompt_encoder.input_image_size
        self.embed_size = prompt_encoder.image_embedding_size
        self.register_buffer("scale", torch.tensor([1.0 / width, 1.0 / height]))
        self.register_buffer(
            "gaussian", prompt_encoder.pe_layer.positional_encoding_gaussian_matrix.detach().clone()
        )
        self.register_buffer("not_a_point", prompt_encoder.not_a_point_embed.weight.detach().clone())
        self.register_buffer(
            "kinds", torch.cat([e.weight for e in prompt_encoder.point_embeddings]).detach().clone()
        )
        self.register_buffer("no_mask", prompt_encoder.no_mask_embed.weight.detach().clone())

    def forward(self, point_coords, point_labels):
        # As SAM2 does: shift clicks to pixel centres, then add one unused
        # "padding" point (at 0, 0, label -1).
        points = torch.cat([point_coords + 0.5, torch.zeros_like(point_coords[:, :1])], dim=1)
        labels = torch.cat([point_labels, -torch.ones_like(point_labels[:, :1])], dim=1)

        # Random-frequency position encoding of each point (SAM2's
        # PositionEmbeddingRandom.forward_with_coords).
        coords = 2 * (points * self.scale) - 1
        coords = 2 * math.pi * (coords @ self.gaussian)
        embedding = torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)

        # The padding point (label -1) becomes the "not a point" embedding;
        # each kind of click adds its own.
        unused = (labels == -1).to(embedding.dtype).unsqueeze(-1)
        embedding = embedding * (1 - unused) + unused * self.not_a_point
        for kind in range(4):
            embedding = embedding + (labels == kind).to(embedding.dtype).unsqueeze(-1) * self.kinds[kind]

        # No mask given: the "no mask" embedding at every position (as SAM2 does).
        dense = self.no_mask.reshape(1, -1, 1, 1).expand(1, -1, *self.embed_size)
        return embedding, dense


def convert(traced, inputs, outputs, precision, description, output_path):
    mlmodel = ct.convert(
        traced,
        inputs=inputs,
        outputs=[ct.TensorType(name=name) for name in outputs],
        minimum_deployment_target=ct.target.iOS16,  # = macOS 13
        compute_precision=PRECISION[precision],
        compute_units=ct.ComputeUnit.ALL,
        convert_to="mlprogram",
    )
    mlmodel.author = "EdgeTAM Contributors"
    mlmodel.short_description = description
    mlmodel.version = "1.0"
    mlmodel.save(output_path)
    print(f"  Saved to {output_path}")


def export_image_encoder(edgetam_export, model, precision, output_path):
    print(f"Exporting Image Encoder ({precision})...")
    encoder = NormalizedImageEncoder(edgetam_export.EdgeTAMImageEncoder(model)).eval()
    with torch.no_grad():
        traced = torch.jit.trace(encoder, torch.rand(1, 3, 1024, 1024))
    image = ct.ImageType(
        name="image", shape=(1, 3, 1024, 1024), scale=1 / 255.0, bias=[0, 0, 0],
        color_layout=ct.colorlayout.RGB,
    )
    convert(traced, [image], ["vision_features", "high_res_feat_0", "high_res_feat_1"],
            precision, "EdgeTAM Image Encoder", output_path)


def export_prompt_encoder(model, precision, output_path):
    print(f"Exporting Prompt Encoder ({precision})...")
    rewrite = ArithmeticPromptEncoder(model.sam_prompt_encoder).eval()

    # One click to include and one to exclude, in the 1024×1024 space.
    coords = torch.tensor([[[512.0, 512.0], [100.0, 900.0]]])
    labels = torch.tensor([[1.0, 0.0]])
    with torch.no_grad():
        theirs = model.sam_prompt_encoder(points=(coords, labels), boxes=None, masks=None)
        for name, mine, original in zip(["sparse", "dense"], rewrite(coords, labels), theirs):
            difference = (mine - original).abs().max().item()
            print(f"  {name} embeddings: largest difference from EdgeTAM's {difference:.2e}")
            if mine.shape != original.shape or difference > MAX_DIFFERENCE:
                raise SystemExit(f"The rewrite doesn't match EdgeTAM's prompt encoder ({name}).")
        traced = torch.jit.trace(rewrite, (coords, labels))

    clicks = ct.RangeDim(1, MAX_CLICKS, default=1)
    inputs = [
        ct.TensorType(name="point_coords", shape=(1, clicks, 2)),
        ct.TensorType(name="point_labels", shape=(1, clicks)),
    ]
    convert(traced, inputs, ["sparse_embeddings", "dense_embeddings"],
            precision, "EdgeTAM Prompt Encoder", output_path)


def export_mask_decoder(model, precision, output_path):
    """All four of the decoder's masks (0: one answer, for a box or several
    clicks; 1-3: three guesses, for one click) with their scores, whether
    the object is there, and each mask's object pointer for the memory.
    (edgetam-1's decoder gave only the three guesses.)"""
    print(f"Exporting Mask Decoder ({precision})...")
    decoder = memory.FullMaskDecoder(model).eval()
    example = (
        torch.randn(1, 256, 64, 64),  # image_embeddings
        torch.randn(1, 2, 256),  # sparse_prompt_embeddings
        torch.randn(1, 256, 64, 64),  # dense_prompt_embeddings
        torch.randn(1, 32, 256, 256),  # high_res_feat_0
        torch.randn(1, 64, 128, 128),  # high_res_feat_1
    )
    with torch.no_grad():
        traced = torch.jit.trace(decoder, example, check_trace=False)
    inputs = [
        ct.TensorType(name="image_embeddings", shape=(1, 256, 64, 64)),
        ct.TensorType(name="sparse_prompt_embeddings", shape=(1, ct.RangeDim(1, MAX_CLICKS + 1), 256)),
        ct.TensorType(name="dense_prompt_embeddings", shape=(1, 256, 64, 64)),
        ct.TensorType(name="high_res_feat_0", shape=(1, 32, 256, 256)),
        ct.TensorType(name="high_res_feat_1", shape=(1, 64, 128, 128)),
    ]
    convert(traced, inputs, ["masks", "iou_pred", "object_score", "object_pointers"],
            precision, "EdgeTAM Mask Decoder", output_path)


def export_memory_encoder(model, precision, output_path):
    print(f"Exporting Memory Encoder ({precision})...")
    encoder = memory.MemoryEncoder(model).eval()
    example = (
        torch.randn(1, 256, 64, 64),  # vision_features (the image encoder's)
        torch.randn(1, 1, 256, 256),  # mask (the decoder's scores)
        torch.tensor([[1.0]]),  # object_score
        torch.tensor([[0.0]]),  # from_clicks
    )
    with torch.no_grad():
        traced = torch.jit.trace(encoder, example, check_trace=False)
    inputs = [
        ct.TensorType(name="vision_features", shape=(1, 256, 64, 64)),
        ct.TensorType(name="mask", shape=(1, 1, 256, 256)),
        ct.TensorType(name="object_score", shape=(1, 1)),
        ct.TensorType(name="from_clicks", shape=(1, 1)),
    ]
    convert(traced, inputs, ["memory"], precision, "EdgeTAM Memory Encoder", output_path)


def export_memory_attention(model, precision, output_path):
    print(f"Exporting Memory Attention ({precision})...")
    memory_pos, vision_pos = memory.constants(model)
    attention = memory.FixedMemoryAttention(model, memory_pos, vision_pos).eval()
    for used in [(1, 1), (4, 4), (7, 16)]:
        difference = memory.check_memory_attention(model, attention, *used)
        print(f"  {used[0]} memories, {used[1]} pointers: largest difference from EdgeTAM's {difference:.2e}")
        if difference > MAX_DIFFERENCE:
            raise SystemExit("The rewrite doesn't match EdgeTAM's memory attention.")
    slots, pointers, tokens = memory.MEMORY_SLOTS, memory.POINTER_SLOTS, memory_pos.shape[1]
    example = (
        torch.randn(1, 256, 64, 64),  # vision_features (the image encoder's)
        torch.randn(1, slots, tokens, 64),  # memory
        torch.ones(1, slots),  # memory_valid
        torch.randn(1, pointers, 256),  # object_pointers
        torch.ones(1, pointers),  # pointer_valid
    )
    with torch.no_grad():
        traced = torch.jit.trace(attention, example, check_trace=False)
    inputs = [
        ct.TensorType(name="vision_features", shape=(1, 256, 64, 64)),
        ct.TensorType(name="memory", shape=(1, slots, tokens, 64)),
        ct.TensorType(name="memory_valid", shape=(1, slots)),
        ct.TensorType(name="object_pointers", shape=(1, pointers, 256)),
        ct.TensorType(name="pointer_valid", shape=(1, pointers)),
    ]
    convert(traced, inputs, ["image_embeddings"], precision, "EdgeTAM Memory Attention", output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sam2_cfg", required=True)
    parser.add_argument("--sam2_checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--precision", choices=sorted(PRECISION), default="float32")
    parser.add_argument("--parts", default=",".join(PARTS), help="which parts to export (comma-separated)")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    edgetam_export = load_edgetam_export()
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    print(f"torch {torch.__version__} | coremltools {ct.__version__}")
    print("Loading EdgeTAM model...")
    GlobalHydra.instance().clear()
    config = os.path.abspath(args.sam2_cfg)
    with initialize_config_dir(config_dir=os.path.dirname(config), version_base=None):
        cfg = compose(config_name=os.path.splitext(os.path.basename(config))[0])
        OmegaConf.resolve(cfg)
        model = instantiate(cfg.model, _recursive_=True)
    edgetam_export._load_checkpoint(model, args.sam2_checkpoint)
    model = model.to("cpu").eval()

    out = lambda part: os.path.join(args.output_dir, f"edgetam_{part}.mlpackage")  # noqa: E731
    parts = args.parts.split(",")
    if "image_encoder" in parts:
        export_image_encoder(edgetam_export, model, args.precision, out("image_encoder"))
    if "prompt_encoder" in parts:
        export_prompt_encoder(model, args.precision, out("prompt_encoder"))
    if "mask_decoder" in parts:
        export_mask_decoder(model, args.precision, out("mask_decoder"))
    if "memory_encoder" in parts:
        export_memory_encoder(model, args.precision, out("memory_encoder"))
    if "memory_attention" in parts:
        export_memory_attention(model, args.precision, out("memory_attention"))
    print("Export completed.")


if __name__ == "__main__":
    main()
