"""EdgeTAM's video memory, rewritten for Core ML with fixed sizes.

EdgeTAM follows an object through a video with a memory of past pictures:

- The mask decoder (here: all four of its outputs, whether the object is in
  the picture, and an "object pointer" per output) makes a picture's mask.
- The memory encoder turns a picture and its mask into a memory: 512 tokens
  of 64 numbers (EdgeTAM's spatial perceiver compresses SAM2's 4,096).
- The memory attention conditions a new picture on the memories of the
  clicked picture and the 6 before it, and on up to 16 object pointers.

The memory attention takes fixed-size inputs, which GPUs prefer: 7 memory
slots and 16 pointer slots, each marked used (1) or empty (0). Empty slots
are left out of the attention by a large negative score, which gives the
same result as not passing them at all.

Slot order for the memories: slot 0 is the clicked picture; slot k (1 to 6)
is the picture k steps before the current one. The pointers: slot 0 is the
clicked picture's; slot k (1 to 15) is the picture k steps before.

Every rewrite here is checked against EdgeTAM's own modules (`check_*`).
"""

import torch
import torch.nn.functional as F

# SAM2's mask score for "no object" (NO_OBJ_SCORE).
NO_OBJECT = -1024.0
# EdgeTAM's num_maskmem: the clicked picture's memory and the 6 before.
MEMORY_SLOTS = 7
# EdgeTAM's max_obj_ptrs_in_encoder.
POINTER_SLOTS = 16
# A score that leaves a token out of the attention.
LEFT_OUT = -1e4


def rope_tables(attention, side):
    """Cos and sin tables for rotary position encoding over a side × side
    grid, from EdgeTAM's own (complex-number) tables."""
    cis = attention.compute_cis(end_x=side, end_y=side)
    return cis.real.float().contiguous(), cis.imag.float().contiguous()


def rotate(x, cos, sin):
    """EdgeTAM's rotary encoding (apply_rotary_enc) with real numbers: each
    pair of numbers turned by its token's angles. x: (..., tokens, dim)."""
    pairs = x.reshape(*x.shape[:-1], -1, 2)
    a, b = pairs[..., 0], pairs[..., 1]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)


def attend(q, k, v, bias=None):
    """One-head attention, as F.scaled_dot_product_attention computes it."""
    scores = q @ k.transpose(-1, -2) / (q.shape[-1] ** 0.5)
    if bias is not None:
        scores = scores + bias
    return torch.softmax(scores, dim=-1) @ v


class FullMaskDecoder(torch.nn.Module):
    """SAM2's mask decoder with all four outputs (0: one answer, for a box or
    several clicks; 1-3: three guesses, for a single click), the score for
    whether the object is in the picture at all (above 0: it is), and each
    output's object pointer for the memory (the "no object" pointer when it
    isn't there)."""

    def __init__(self, model):
        super().__init__()
        self.decoder = model.sam_mask_decoder
        self.obj_ptr_proj = model.obj_ptr_proj
        with torch.no_grad():
            self.register_buffer("image_pe", model.sam_prompt_encoder.get_dense_pe().clone())
        self.register_buffer("no_obj_ptr", model.no_obj_ptr.detach().clone())

    def forward(self, image_embeddings, sparse_prompt_embeddings, dense_prompt_embeddings,
                high_res_feat_0, high_res_feat_1):
        masks, iou_pred, tokens, object_score = self.decoder.predict_masks(
            image_embeddings=image_embeddings,
            image_pe=self.image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings,
            repeat_image=False,
            high_res_features=[high_res_feat_0, high_res_feat_1],
        )
        # As SAM2's _forward_sam_heads (fixed_no_obj_ptr, a hard choice).
        appearing = (object_score > 0).float().unsqueeze(-1)
        pointers = appearing * self.obj_ptr_proj(tokens) + (1 - appearing) * self.no_obj_ptr
        return masks, iou_pred, object_score, pointers


class MemoryEncoder(torch.nn.Module):
    """SAM2's _encode_new_memory with EdgeTAM's spatial perceiver: a picture
    (the image encoder's vision_features) and its mask (the decoder's 256 ×
    256 scores, NO_OBJECT where the object isn't there) become a memory."""

    def __init__(self, model):
        super().__init__()
        self.memory_encoder = model.memory_encoder
        self.perceiver = model.spatial_perceiver
        # The image encoder's output has this added for pictures with no
        # memory (directly_add_no_mem_embed); the memory takes it away.
        self.register_buffer("no_mem", model.no_mem_embed.detach().reshape(1, -1, 1, 1).clone())
        # Added to the memory of a picture without the object (EdgeTAM has none).
        no_obj = model.no_obj_embed_spatial
        self.has_no_obj = no_obj is not None
        if self.has_no_obj:
            self.register_buffer("no_obj", no_obj.detach().reshape(1, -1, 1, 1).clone())
        self.scale = float(model.sigmoid_scale_for_mem_enc)
        self.bias = float(model.sigmoid_bias_for_mem_enc)
        self.image_size = int(model.image_size)

    def forward(self, vision_features, mask, object_score, from_clicks):
        """from_clicks (1, 1): 1 for the clicked picture, whose mask is
        remembered exactly as shown, all or nothing (SAM2's video predictor
        sets binarize_mask_from_pts_for_mem_enc); 0 for a followed one."""
        pix_feat = vision_features - self.no_mem
        high_res = F.interpolate(mask, size=(self.image_size, self.image_size),
                                 mode="bilinear", align_corners=False)
        exact = (high_res > 0).float()
        clicked = from_clicks.reshape(-1, 1, 1, 1)
        shown = clicked * exact + (1 - clicked) * torch.sigmoid(high_res)
        mask_for_mem = shown * self.scale + self.bias
        out = self.memory_encoder(pix_feat, mask_for_mem, skip_mask_sigmoid=True)
        features = out["vision_features"]
        if self.has_no_obj:
            appearing = (object_score > 0).float().reshape(-1, 1, 1, 1)
            features = features + (1 - appearing) * self.no_obj
        memory, _ = self.perceiver(features, out["vision_pos_enc"][0])
        return memory


class FixedMemoryAttention(torch.nn.Module):
    """EdgeTAM's memory attention over fixed slots (see the top of this
    file), with the rotary encoding in real numbers."""

    def __init__(self, model, memory_pos, vision_pos):
        """memory_pos: the position of a memory's 512 tokens, (1, 512, 64),
        the same for every memory. vision_pos: the image encoder's position
        map for the 64 × 64 features, (1, 256, 64, 64)."""
        super().__init__()
        attention = model.memory_attention
        self.layers = attention.layers
        self.norm = attention.norm
        self.side = vision_pos.shape[-1]
        self.register_buffer("no_mem", model.no_mem_embed.detach().reshape(1, -1, 1, 1).clone())
        self.register_buffer("vision_pos", vision_pos.flatten(2).transpose(1, 2).clone())

        # Each slot's positions: the memory's, plus its place in time
        # (maskmem_tpos_enc: index 6 for the clicked picture, k - 1 for the
        # picture k steps before).
        tpos = model.maskmem_tpos_enc.detach().reshape(MEMORY_SLOTS, -1)
        times = [MEMORY_SLOTS - 1] + list(range(MEMORY_SLOTS - 1))
        slots = [memory_pos[0] + tpos[t] for t in times]
        self.register_buffer("memory_pos", torch.stack(slots).reshape(1, -1, memory_pos.shape[-1]))
        self.tokens = memory_pos.shape[1]

        first = self.layers[0]
        cos, sin = rope_tables(first.self_attn, self.side)
        self.register_buffer("cos_q", cos)
        self.register_buffer("sin_q", sin)
        k_sizes = first.cross_attn_image.freqs_cis_k.shape[0]
        k_side = int(round(k_sizes ** 0.5))
        cos, sin = rope_tables(first.cross_attn_image, k_side)
        self.register_buffer("cos_k", cos)
        self.register_buffer("sin_k", sin)
        self.rope_tokens = k_sizes

    def forward(self, vision_features, memory, memory_valid, pointers, pointer_valid):
        """vision_features: (1, 256, 64, 64) from the image encoder.
        memory: (1, 7, 512, 64). memory_valid: (1, 7), 1 or 0.
        pointers: (1, 16, 256). pointer_valid: (1, 16), 1 or 0.
        Gives the picture's features with the memory, for the decoder."""
        channels = vision_features.shape[1]
        current = (vision_features - self.no_mem).flatten(2).transpose(1, 2)
        output = current + 0.1 * self.vision_pos  # pos_enc_at_input

        slots, tokens, mem_dim = memory.shape[1], memory.shape[2], memory.shape[3]
        spatial = memory.reshape(1, slots * tokens, mem_dim)
        # Each 256-number pointer becomes 4 tokens of 64 (SAM2's split).
        pointer_tokens = pointers.reshape(1, -1, mem_dim)
        per_pointer = pointer_tokens.shape[1] // pointers.shape[1]
        keys_in = torch.cat([spatial + self.memory_pos, pointer_tokens], dim=1)
        values_in = torch.cat([spatial, pointer_tokens], dim=1)
        left_out = torch.cat([
            (memory_valid - 1).unsqueeze(-1).expand(1, slots, tokens).reshape(1, -1),
            (pointer_valid - 1).unsqueeze(-1).expand(1, pointers.shape[1], per_pointer).reshape(1, -1),
        ], dim=1) * -LEFT_OUT
        bias = left_out.unsqueeze(1)

        for layer in self.layers:
            # Self-attention (pos_enc_at_attn is off).
            tgt2 = layer.norm1(output)
            sa = layer.self_attn
            q = rotate(sa.q_proj(tgt2), self.cos_q, self.sin_q)
            k = rotate(sa.k_proj(tgt2), self.cos_q, self.sin_q)
            output = output + sa.out_proj(attend(q, k, sa.v_proj(tgt2)))

            # Cross-attention to the memory: keys with positions, and the
            # rotary encoding on each memory's last 256 (its 16 × 16 grid).
            tgt2 = layer.norm2(output)
            ca = layer.cross_attn_image
            q = rotate(ca.q_proj(tgt2), self.cos_q, self.sin_q)
            k = ca.k_proj(keys_in)
            k_spatial = k[:, : slots * tokens].reshape(1, slots, tokens, -1)
            no_rope = tokens - self.rope_tokens
            k_spatial = torch.cat([
                k_spatial[:, :, :no_rope],
                rotate(k_spatial[:, :, no_rope:], self.cos_k, self.sin_k),
            ], dim=2).reshape(1, slots * tokens, -1)
            k = torch.cat([k_spatial, k[:, slots * tokens:]], dim=1)
            output = output + ca.out_proj(attend(q, k, ca.v_proj(values_in), bias))

            tgt2 = layer.norm3(output)
            output = output + layer.linear2(layer.activation(layer.linear1(tgt2)))

        output = self.norm(output)
        return output.transpose(1, 2).reshape(1, channels, self.side, self.side)


def constants(model):
    """The memory's token positions (1, 512, 64) and the image encoder's
    64 × 64 position map (1, 256, 64, 64): the same for every picture."""
    with torch.no_grad():
        backbone = model.forward_image(torch.zeros(1, 3, model.image_size, model.image_size))
        vision_pos = backbone["vision_pos_enc"][-1]
        features = backbone["backbone_fpn"][-1]
        side = model.image_size // 4
        out = model.memory_encoder(features, torch.zeros(1, 1, side * 4, side * 4), skip_mask_sigmoid=True)
        _, memory_pos = model.spatial_perceiver(out["vision_features"], out["vision_pos_enc"][0])
    return memory_pos, vision_pos


def check_memory_attention(model, rewrite, used_memories, used_pointers):
    """The rewrite against EdgeTAM's own memory attention, with only the
    used slots passed to EdgeTAM's (as SAM2 does). Gives the largest
    difference."""
    torch.manual_seed(used_memories * 100 + used_pointers)
    vision = torch.randn(1, 256, 64, 64)
    memory = torch.randn(1, MEMORY_SLOTS, rewrite.tokens, 64)
    pointers = torch.randn(1, POINTER_SLOTS, 256)
    memory_valid = torch.zeros(1, MEMORY_SLOTS)
    memory_valid[0, :used_memories] = 1
    pointer_valid = torch.zeros(1, POINTER_SLOTS)
    pointer_valid[0, :used_pointers] = 1
    with torch.no_grad():
        mine = rewrite(vision, memory, memory_valid, pointers, pointer_valid)

        # EdgeTAM's way: (tokens, batch, channels), only what's used.
        current = (vision - rewrite.no_mem).flatten(2).permute(2, 0, 1)
        vision_pos = rewrite.vision_pos.transpose(0, 1)
        memory_pos = rewrite.memory_pos.reshape(MEMORY_SLOTS, rewrite.tokens, 64)
        spatial = memory[0, :used_memories].reshape(-1, 1, 64)
        spatial_pos = memory_pos[:used_memories].reshape(-1, 1, 64)
        pointer_tokens = pointers[0, :used_pointers].reshape(-1, 1, 64)
        theirs = model.memory_attention(
            curr=[current],
            curr_pos=[vision_pos],
            memory=torch.cat([spatial, pointer_tokens], dim=0),
            memory_pos=torch.cat([spatial_pos, torch.zeros_like(pointer_tokens)], dim=0),
            num_obj_ptr_tokens=pointer_tokens.shape[0],
            num_spatial_mem=used_memories,
        )
        theirs = theirs.permute(1, 2, 0).reshape(1, 256, 64, 64)
    return (mine - theirs).abs().max().item()
