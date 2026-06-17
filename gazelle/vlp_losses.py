"""
VLP loss functions and patch mask utilities for gaze estimation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ---------------------------------------------------------------------------
# InfoNCE loss
# ---------------------------------------------------------------------------
def info_nce_loss(
    visual_feats: torch.Tensor,
    text_feats: torch.Tensor,
    temperature: float = 0.07,
    logit_scale: nn.Parameter = None,
) -> torch.Tensor:
    """
    Batch-wise InfoNCE loss (symmetric cross-entropy).

    Args:
        visual_feats: [B, D] visual features
        text_feats: [B, D] text features
        temperature: fixed temperature (used if logit_scale is None)
        logit_scale: optional learnable logit scale (like CLIP's logit_scale)
    Returns:
        scalar loss
    """
    visual_feats = F.normalize(visual_feats, dim=-1)
    text_feats = F.normalize(text_feats, dim=-1)

    # Use learnable scale if provided, otherwise use fixed temperature
    if logit_scale is not None:
        scale = logit_scale.exp().clamp(max=100.0)
    else:
        scale = 1.0 / temperature

    logits = visual_feats @ text_feats.t() * scale  # [B, B]
    labels = torch.arange(logits.shape[0], device=logits.device)

    loss_v2t = F.cross_entropy(logits, labels)
    loss_t2v = F.cross_entropy(logits.t(), labels)
    return (loss_v2t + loss_t2v) / 2.0


# ---------------------------------------------------------------------------
# Patch mask generation
# ---------------------------------------------------------------------------
def make_head_patch_mask(bboxes: torch.Tensor, patch_h: int, patch_w: int) -> torch.Tensor:
    """
    Generate binary patch masks from normalized head bboxes.

    Args:
        bboxes: [B, 4] normalized (x1, y1, x2, y2) in [0, 1]
        patch_h, patch_w: patch grid dimensions
    Returns:
        masks: [B, patch_h, patch_w] binary masks
    """
    B = bboxes.shape[0]
    masks = torch.zeros(B, patch_h, patch_w, device=bboxes.device)

    for b in range(B):
        x1, y1, x2, y2 = bboxes[b]
        # Convert to patch coordinates
        px1 = int(x1.item() * patch_w)
        py1 = int(y1.item() * patch_h)
        px2 = max(px1 + 1, int(x2.item() * patch_w))
        py2 = max(py1 + 1, int(y2.item() * patch_h))
        # Clamp
        px1 = max(0, min(px1, patch_w - 1))
        py1 = max(0, min(py1, patch_h - 1))
        px2 = max(px1 + 1, min(px2, patch_w))
        py2 = max(py1 + 1, min(py2, patch_h))
        masks[b, py1:py2, px1:px2] = 1.0

    return masks


def make_gaze_patch_mask(
    gazex: torch.Tensor,
    gazey: torch.Tensor,
    patch_h: int,
    patch_w: int,
    sigma: float = 3.0,
) -> torch.Tensor:
    """
    Generate Gaussian patch masks from gaze points.

    Args:
        gazex: [B] normalized gaze x in [0, 1] (or negative for out-of-frame)
        gazey: [B] normalized gaze y in [0, 1]
        patch_h, patch_w: patch grid dimensions
        sigma: Gaussian sigma in patch units
    Returns:
        masks: [B, patch_h, patch_w] Gaussian masks (0 for out-of-frame)
    """
    B = gazex.shape[0]
    masks = torch.zeros(B, patch_h, patch_w, device=gazex.device)

    for b in range(B):
        gx = gazex[b].item()
        gy = gazey[b].item()
        if gx < 0 or gy < 0:
            continue  # out-of-frame, leave mask as zeros

        # Convert to patch coordinates
        cx = gx * patch_w
        cy = gy * patch_h

        # Generate Gaussian
        yy, xx = torch.meshgrid(
            torch.arange(patch_h, device=gazex.device, dtype=torch.float32),
            torch.arange(patch_w, device=gazex.device, dtype=torch.float32),
            indexing='ij',
        )
        g = torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        masks[b] = g

    return masks


# ---------------------------------------------------------------------------
# Local alignment loss
# ---------------------------------------------------------------------------
def local_alignment_loss(
    dino_patches: torch.Tensor,
    head_tokens_out: torch.Tensor,
    gaze_tokens_out: torch.Tensor,
    bboxes: torch.Tensor,
    gazex: torch.Tensor,
    gazey: torch.Tensor,
    patch_h: int,
    patch_w: int,
    sigma: float = 3.0,
    dino_proj: torch.nn.Module = None,
) -> torch.Tensor:
    """
    Local region–text token alignment loss.

    For head: weighted pool DINO patches by head mask, compare with HEAD_TOKENS.
    For gaze: weighted pool DINO patches by gaze Gaussian mask, compare with GAZE_TOKENS.

    Args:
        dino_patches: [B, H*W, dino_dim]
        head_tokens_out: [B, D] pooled HEAD token features (after projection)
        gaze_tokens_out: [B, D] pooled GAZE token features (after projection)
        bboxes: [B, 4] normalized
        gazex, gazey: [B] normalized gaze coords
        patch_h, patch_w: patch grid size
        sigma: gaze Gaussian sigma
        dino_proj: optional DinoClipProjector.dino_proj to project pooled DINO features
    Returns:
        scalar loss
    """
    B = dino_patches.shape[0]
    dino_dim = dino_patches.shape[-1]

    head_masks = make_head_patch_mask(bboxes, patch_h, patch_w)  # [B, H, W]
    gaze_masks = make_gaze_patch_mask(gazex, gazey, patch_h, patch_w, sigma)  # [B, H, W]

    total_loss = torch.tensor(0.0, device=dino_patches.device)
    count = 0

    # Head local alignment
    head_mask_flat = head_masks.reshape(B, -1)  # [B, H*W]
    head_mask_sum = head_mask_flat.sum(dim=1, keepdim=True).clamp(min=1e-6)  # [B, 1]
    head_mask_norm = head_mask_flat / head_mask_sum  # [B, H*W]
    # Weighted pool: [B, H*W, D] * [B, H*W, 1] -> sum -> [B, D]
    head_visual = (dino_patches * head_mask_norm.unsqueeze(-1)).sum(dim=1)  # [B, dino_dim]
    if dino_proj is not None:
        head_visual = dino_proj(head_visual)  # [B, align_dim]
    head_sim = F.cosine_similarity(head_visual, head_tokens_out, dim=-1)  # [B]
    total_loss = total_loss + (1.0 - head_sim).mean()
    count += 1

    # Gaze local alignment (skip if all out-of-frame)
    gaze_mask_flat = gaze_masks.reshape(B, -1)
    gaze_mask_sum = gaze_mask_flat.sum(dim=1, keepdim=True).clamp(min=1e-6)
    gaze_valid = (gaze_mask_flat.sum(dim=1) > 0.1)  # [B] bool
    if gaze_valid.any():
        gaze_mask_norm = gaze_mask_flat / gaze_mask_sum
        gaze_visual = (dino_patches * gaze_mask_norm.unsqueeze(-1)).sum(dim=1)  # [B, dino_dim]
        if dino_proj is not None:
            gaze_visual = dino_proj(gaze_visual)  # [B, align_dim]
        gaze_sim = F.cosine_similarity(gaze_visual, gaze_tokens_out, dim=-1)
        gaze_loss = (1.0 - gaze_sim)[gaze_valid].mean()
        total_loss = total_loss + gaze_loss
        count += 1

    return total_loss / max(count, 1)


# ---------------------------------------------------------------------------
# Orthogonal constraint for bias tokens
# ---------------------------------------------------------------------------
def orthogonal_loss(bias_tokens_list: list) -> torch.Tensor:
    """
    Orthogonal separation constraint between different bias token types.
    Prevents different bias tokens from collapsing to the same direction.

    Args:
        bias_tokens_list: list of [N_i, D] tensors (view, saliency, dataset)
    Returns:
        scalar loss
    """
    if len(bias_tokens_list) < 2:
        return torch.tensor(0.0, device=bias_tokens_list[0].device)

    total_loss = torch.tensor(0.0, device=bias_tokens_list[0].device)
    count = 0
    for i in range(len(bias_tokens_list)):
        for j in range(i + 1, len(bias_tokens_list)):
            # Normalize each token set
            a = F.normalize(bias_tokens_list[i], dim=-1)  # [N_i, D]
            b = F.normalize(bias_tokens_list[j], dim=-1)  # [N_j, D]
            # Cross cosine similarity: [N_i, N_j]
            sim = a @ b.t()
            total_loss = total_loss + sim.abs().mean()
            count += 1

    return total_loss / max(count, 1)


# ---------------------------------------------------------------------------
# Norm constraint for bias tokens
# ---------------------------------------------------------------------------
def norm_constraint(bias_tokens_list: list) -> torch.Tensor:
    """
    L2 norm penalty on bias tokens to prevent excessive magnitude.

    Args:
        bias_tokens_list: list of [N_i, D] tensors
    Returns:
        scalar loss
    """
    total_loss = torch.tensor(0.0, device=bias_tokens_list[0].device)
    for tokens in bias_tokens_list:
        total_loss = total_loss + tokens.norm(dim=-1).mean()
    return total_loss / len(bias_tokens_list)
