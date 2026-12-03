"""Follows an object through pictures with the Core ML models, as SAM2's
video predictor does with EdgeTAM in PyTorch. This is how an app uses the
edgetam-2 models (ClipzalEdits does the same in Rust); check.py compares
it with PyTorch.

For each picture:
1. The image encoder gives its features.
2. The clicked picture: the prompt encoder and the decoder turn the clicks
   into a mask. Any other: the memory attention conditions the features on
   the memory (the clicked picture's and the 6 before), and the decoder
   makes the mask with no clicks.
3. Which of the decoder's four masks: with 0 or 1 click, the best of the
   three guesses (by their scores); with 2 or more, the single answer,
   unless it's unstable (then the best guess). Its object pointer goes with
   it, except that with 2 or more clicks the pointer is always the single
   answer's (as SAM2).
4. If the object score is 0 or below, the object isn't there: the mask is
   NO_OBJECT everywhere.
5. The memory encoder turns the picture and its mask into the picture's
   memory, kept with its object pointer. The clicked picture's mask is
   remembered all or nothing (from_clicks = 1), as SAM2's video predictor
   does.
"""

import os

import coremltools as ct
import numpy as np
from PIL import Image

NO_OBJECT = -1024.0
MEMORY_SLOTS = 7
POINTER_SLOTS = 16
# SAM2's dynamic_multimask_stability_delta and _thresh.
STABILITY_DELTA = 0.05
STABILITY_THRESHOLD = 0.98
PARTS = ["image_encoder", "prompt_encoder", "mask_decoder", "memory_encoder", "memory_attention"]


def stability(logits):
    """SAM2's stability score: the mask above +delta over the mask above -delta."""
    inner = (logits > STABILITY_DELTA).sum()
    outer = (logits > -STABILITY_DELTA).sum()
    return 1.0 if outer == 0 else inner / outer


def choose(masks, scores, clicks):
    """Which mask (0 to 3) and which object pointer (0 to 3) to keep."""
    best_guess = 1 + int(np.argmax(scores[1:]))
    if clicks <= 1:
        return best_guess, best_guess
    if stability(masks[0]) >= STABILITY_THRESHOLD:
        return 0, 0
    return best_guess, 0


class Tracker:
    def __init__(self, models_dir, compute_units=ct.ComputeUnit.ALL):
        self.models = {
            part: ct.models.MLModel(os.path.join(models_dir, f"edgetam_{part}.mlpackage"),
                                    compute_units=compute_units)
            for part in PARTS
        }

    def encode(self, picture):
        """A PIL picture, any size: stretched to 1024 × 1024 as SAM2 does."""
        return self.models["image_encoder"].predict({"image": picture.convert("RGB").resize((1024, 1024))})

    def decode(self, embeddings, features, coords, labels):
        """coords in the 1024 × 1024 space; label -1 for "no click"."""
        prompts = self.models["prompt_encoder"].predict({
            "point_coords": np.asarray(coords, np.float32).reshape(1, -1, 2),
            "point_labels": np.asarray(labels, np.float32).reshape(1, -1),
        })
        return self.models["mask_decoder"].predict({
            "image_embeddings": embeddings,
            "sparse_prompt_embeddings": prompts["sparse_embeddings"],
            "dense_prompt_embeddings": prompts["dense_embeddings"],
            "high_res_feat_0": features["high_res_feat_0"],
            "high_res_feat_1": features["high_res_feat_1"],
        })

    def remember(self, features, mask, score, from_clicks):
        out = self.models["memory_encoder"].predict({
            "vision_features": features["vision_features"],
            "mask": mask.reshape(1, 1, 256, 256).astype(np.float32),
            "object_score": np.array([[score]], np.float32),
            "from_clicks": np.array([[1.0 if from_clicks else 0.0]], np.float32),
        })
        return out["memory"][0]

    def keep(self, decoded, clicks):
        """The mask (256 × 256 scores) and object pointer to keep."""
        masks, scores = decoded["masks"][0], decoded["iou_pred"][0]
        mask_index, pointer_index = choose(masks, scores, clicks)
        score = float(decoded["object_score"].reshape(-1)[0])
        mask = masks[mask_index] if score > 0 else np.full((256, 256), NO_OBJECT, np.float32)
        return mask, decoded["object_pointers"][0, pointer_index], score

    def track(self, pictures, clicks):
        """Masks (256 × 256 scores) for every picture, following the object
        under `clicks` (x, y as shares of the width and height, all to
        include) on the first picture."""
        memories, pointers, masks = {}, {}, []
        for index, picture in enumerate(pictures):
            features = self.encode(picture)
            if index == 0:
                coords = [(x * 1024, y * 1024) for x, y in clicks]
                decoded = self.decode(features["vision_features"], features, coords, [1] * len(coords))
                mask, pointer, score = self.keep(decoded, len(coords))
            else:
                memory = np.zeros((1, MEMORY_SLOTS, 512, 64), np.float32)
                memory_valid = np.zeros((1, MEMORY_SLOTS), np.float32)
                pointer_in = np.zeros((1, POINTER_SLOTS, 256), np.float32)
                pointer_valid = np.zeros((1, POINTER_SLOTS), np.float32)
                # Slot 0: the clicked picture; slot k: the picture k before.
                for slot in range(MEMORY_SLOTS):
                    source = 0 if slot == 0 else index - slot
                    if (slot == 0 or source > 0) and source in memories:
                        memory[0, slot] = memories[source]
                        memory_valid[0, slot] = 1
                for slot in range(POINTER_SLOTS):
                    source = 0 if slot == 0 else index - slot
                    if (slot == 0 or source > 0) and source in pointers:
                        pointer_in[0, slot] = pointers[source]
                        pointer_valid[0, slot] = 1
                conditioned = self.models["memory_attention"].predict({
                    "vision_features": features["vision_features"],
                    "memory": memory, "memory_valid": memory_valid,
                    "object_pointers": pointer_in, "pointer_valid": pointer_valid,
                })["image_embeddings"]
                decoded = self.decode(conditioned, features, [(0, 0)], [-1])
                mask, pointer, score = self.keep(decoded, 0)
            memories[index] = self.remember(features, mask, score, from_clicks=index == 0)
            pointers[index] = pointer
            masks.append(mask)
        return masks
