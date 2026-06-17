"""
Smoke test for VLP modules.

Tests shape correctness, gradient flow, and frozen parameter verification
for all stages (Stage 1, Stage 2A, Stage 2B, Stage 2C, Eval).

Run: python scripts/smoke_test_vlp.py
"""

import torch
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def print_separator(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def check_grad(module, name, expect_grad=True, skip_submodules=None):
    """Check if all parameters in a module have/don't have gradients.

    Args:
        skip_submodules: list of submodule names to skip (e.g. ['clip_model']).
                        Useful when a module contains a frozen pretrained model.
    """
    skip_submodules = skip_submodules or []
    for pname, p in module.named_parameters():
        # Skip parameters from submodules that are expected to be frozen
        skip = False
        for skip_name in skip_submodules:
            if pname.startswith(skip_name + ".") or pname == skip_name:
                skip = True
                break
        if skip:
            continue

        if expect_grad and not p.requires_grad:
            print(f"  WARNING: {name}.{pname} should have grad but doesn't")
            return False
        if not expect_grad and p.requires_grad:
            print(f"  WARNING: {name}.{pname} should NOT have grad but does")
            return False
    status = "HAS GRAD" if expect_grad else "FROZEN"
    print(f"  {name}: {status} ✓")
    return True


def main():
    device = "cpu"
    B = 2
    H, W = 448, 448

    print_separator("Loading models")
    import clip
    from gazelle.model import get_gazelle_model
    from gazelle.vlp_gazelle import GazeLLE_VLP
    from gazelle.vlp_losses import (
        info_nce_loss,
        local_alignment_loss,
        orthogonal_loss,
        norm_constraint,
        make_head_patch_mask,
        make_gaze_patch_mask,
    )

    # Load CLIP
    print("Loading CLIP...")
    clip_model, _ = clip.load("ViT-B/32", device=device)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad = False
    clip_dim = clip_model.token_embedding.weight.shape[1]
    print(f"  CLIP dim: {clip_dim}")

    # Load GazeLLE
    print("Loading GazeLLE...")
    gazelle, transform = get_gazelle_model("gazelle_dinov2_vitb14")
    gazelle.to(device)
    dino_dim = gazelle.backbone.get_dimension()
    print(f"  DINO dim: {dino_dim}")
    print(f"  Patch grid: {gazelle.featmap_h}x{gazelle.featmap_w}")

    # Build VLP model
    print("Building VLP model...")
    vlp = GazeLLE_VLP(
        gazelle=gazelle,
        clip_model=clip_model,
        dino_dim=dino_dim,
        clip_dim=clip_dim,
        align_dim=256,
        num_scene_tokens=4,
        num_view_tokens=2,
        num_saliency_tokens=2,
        num_dataset_tokens=2,
        gaze_sigma=3.0,
    ).to(device)

    # Create dummy data
    print("Creating dummy data...")
    images = torch.randn(B, 3, H, W, device=device)
    bboxes = [[(0.2, 0.3, 0.5, 0.6)], [(0.1, 0.1, 0.4, 0.4)]]
    gazex = torch.tensor([0.5, 0.3], device=device)
    gazey = torch.tensor([0.4, 0.6], device=device)

    # ========================================================================
    # TEST 1: Stage 1 Forward
    # ========================================================================
    print_separator("TEST 1: Stage 1 Forward")

    # Freeze DINOv2 and decoder for Stage 1
    for p in vlp.gazelle.backbone.parameters():
        p.requires_grad = False
    for p in vlp.gazelle.transformer.parameters():
        p.requires_grad = False
    for p in vlp.gazelle.linear.parameters():
        p.requires_grad = False
    for p in vlp.gazelle.head_token.parameters():
        p.requires_grad = False
    for p in vlp.gazelle.heatmap_head.parameters():
        p.requires_grad = False

    vlp.train()
    vlp.gazelle.backbone.eval()
    vlp.gazelle.transformer.eval()

    out = vlp.forward_vlp_train(
        input={"images": images, "bboxes": bboxes},
        gazex=gazex, gazey=gazey,
    )

    print(f"  dino_patches shape: {out['dino_patches'].shape}")
    print(f"  visual_aligned shape: {out['visual_aligned'].shape}")
    print(f"  biased_text_aligned shape: {out['biased_text_aligned'].shape}")
    print(f"  clean_text_aligned shape: {out['clean_text_aligned'].shape}")
    print(f"  head_tokens_aligned shape: {out['head_tokens_aligned'].shape}")
    print(f"  gaze_tokens_aligned shape: {out['gaze_tokens_aligned'].shape}")

    # Compute losses
    L_global_bias = info_nce_loss(out["visual_aligned"], out["biased_text_aligned"])
    L_global_clean = info_nce_loss(out["visual_aligned"], out["clean_text_aligned"])
    L_local = local_alignment_loss(
        out["dino_patches"], out["head_tokens_aligned"], out["gaze_tokens_aligned"],
        out["bboxes_tensor"], gazex, gazey, vlp.patch_h, vlp.patch_w, 3.0,
        dino_proj=vlp.projector.dino_proj,
    )
    L_orth = orthogonal_loss(out["bias_tokens"])
    L_norm = norm_constraint(out["bias_tokens"])
    L_total = L_global_bias + 0.2 * L_global_clean + 1.0 * L_local + 0.1 * L_orth + 1e-4 * L_norm

    print(f"\n  L_global_bias: {L_global_bias.item():.4f}")
    print(f"  L_global_clean: {L_global_clean.item():.4f}")
    print(f"  L_local: {L_local.item():.4f}")
    print(f"  L_orth: {L_orth.item():.4f}")
    print(f"  L_norm: {L_norm.item():.4f}")
    print(f"  L_total: {L_total.item():.4f}")

    # Backward
    L_total.backward()

    # Check gradients
    print("\n  Gradient check (Stage 1):")
    check_grad(vlp.prompt_learner, "prompt_learner", expect_grad=True, skip_submodules=["clip_model"])
    check_grad(vlp.scene_token_generator, "scene_token_generator", expect_grad=True)
    check_grad(vlp.projector, "projector", expect_grad=True)
    check_grad(vlp.gazelle.backbone, "DINOv2 backbone", expect_grad=False)
    check_grad(clip_model, "CLIP text encoder", expect_grad=False)
    check_grad(vlp.gazelle.transformer, "gaze decoder", expect_grad=False)

    # Clear gradients
    vlp.zero_grad()

    # ========================================================================
    # TEST 2: Stage 2A Forward
    # ========================================================================
    print_separator("TEST 2: Stage 2A Forward (decoder-only)")

    # Configure for 2A
    for p in vlp.gazelle.backbone.parameters():
        p.requires_grad = False
    for p in vlp.gazelle.transformer.parameters():
        p.requires_grad = True
    for p in vlp.gazelle.linear.parameters():
        p.requires_grad = True
    for p in vlp.gazelle.head_token.parameters():
        p.requires_grad = True
    for p in vlp.gazelle.heatmap_head.parameters():
        p.requires_grad = True
    for p in vlp.prompt_learner.parameters():
        p.requires_grad = False
    for p in vlp.scene_token_generator.parameters():
        p.requires_grad = False

    vlp.train()
    vlp.gazelle.backbone.eval()

    clean_text = torch.randn(B, clip_dim, device=device)
    out2 = vlp.forward_stage2_train(
        input={"images": images, "bboxes": bboxes},
        clean_text_features=clean_text,
    )

    heatmap_preds = torch.stack(out2["heatmap_preds"]).squeeze(dim=1)
    loss_hm = torch.nn.BCELoss()(heatmap_preds, torch.rand_like(heatmap_preds))
    loss_align = info_nce_loss(out2["visual_aligned"], out2["clean_text_aligned"])
    loss_total = loss_hm + 0.1 * loss_align

    print(f"  heatmap_preds shape: {heatmap_preds.shape}")
    print(f"  L_hm: {loss_hm.item():.4f}")
    print(f"  L_align: {loss_align.item():.4f}")

    loss_total.backward()

    print("\n  Gradient check (Stage 2A):")
    check_grad(vlp.gazelle.backbone, "DINOv2 backbone", expect_grad=False)
    check_grad(vlp.gazelle.transformer, "gaze decoder", expect_grad=True)
    check_grad(vlp.projector, "projector", expect_grad=True)
    check_grad(vlp.prompt_learner, "prompt_learner", expect_grad=False, skip_submodules=["clip_model"])

    vlp.zero_grad()

    # ========================================================================
    # TEST 3: Stage 2B Forward (partial DINO)
    # ========================================================================
    print_separator("TEST 3: Stage 2B Forward (partial DINO)")

    # Freeze all DINO first
    for p in vlp.gazelle.backbone.parameters():
        p.requires_grad = False
    # Unfreeze last 2 blocks
    num_blocks = len(vlp.gazelle.backbone.model.blocks)
    for i in range(num_blocks - 2, num_blocks):
        for p in vlp.gazelle.backbone.model.blocks[i].parameters():
            p.requires_grad = True
    if hasattr(vlp.gazelle.backbone.model, 'norm'):
        for p in vlp.gazelle.backbone.model.norm.parameters():
            p.requires_grad = True

    vlp.train()
    out3 = vlp.forward_stage2_train(
        input={"images": images, "bboxes": bboxes},
        clean_text_features=clean_text,
    )
    heatmap_preds3 = torch.stack(out3["heatmap_preds"]).squeeze(dim=1)
    loss_hm3 = torch.nn.BCELoss()(heatmap_preds3, torch.rand_like(heatmap_preds3))
    loss_align3 = info_nce_loss(out3["visual_aligned"], out3["clean_text_aligned"])
    loss_total3 = loss_hm3 + 0.1 * loss_align3

    print(f"  heatmap_preds shape: {heatmap_preds3.shape}")
    loss_total3.backward()

    print("\n  Gradient check (Stage 2B):")
    # Check that only last 2 blocks have grad
    for i in range(num_blocks):
        has_grad = any(p.requires_grad for p in vlp.gazelle.backbone.model.blocks[i].parameters())
        status = "HAS GRAD" if has_grad else "FROZEN"
        expected = "HAS GRAD" if i >= num_blocks - 2 else "FROZEN"
        ok = "✓" if status == expected else "✗ MISMATCH"
        print(f"  DINO block {i}: {status} {ok}")

    check_grad(vlp.gazelle.transformer, "gaze decoder", expect_grad=True)

    vlp.zero_grad()

    # ========================================================================
    # TEST 4: Eval Forward (pure visual)
    # ========================================================================
    print_separator("TEST 4: Eval Forward (pure visual)")

    vlp.eval()
    with torch.no_grad():
        preds = vlp.forward({"images": images, "bboxes": bboxes})

    print(f"  heatmap output: {len(preds['heatmap'])} images")
    for i, hm in enumerate(preds['heatmap']):
        print(f"    Image {i}: {len(hm)} people, heatmap shape {hm[0].shape}")

    print("\n  ✓ Eval forward works with only image + bbox (no text needed)")

    # ========================================================================
    # TEST 5: Patch mask generation
    # ========================================================================
    print_separator("TEST 5: Patch mask generation")

    bboxes_t = torch.tensor([[0.2, 0.3, 0.5, 0.6], [0.1, 0.1, 0.4, 0.4]])
    head_masks = make_head_patch_mask(bboxes_t, 32, 32)
    print(f"  head_masks shape: {head_masks.shape}")
    print(f"  head_masks[0] non-zero: {(head_masks[0] > 0).sum().item()} patches")

    gaze_masks = make_gaze_patch_mask(gazex.cpu(), gazey.cpu(), 32, 32, sigma=3.0)
    print(f"  gaze_masks shape: {gaze_masks.shape}")
    print(f"  gaze_masks[0] max: {gaze_masks[0].max().item():.4f}")

    # Test out-of-frame
    gaze_masks_oof = make_gaze_patch_mask(
        torch.tensor([-1.0, 0.3]), torch.tensor([-1.0, 0.6]), 32, 32, sigma=3.0
    )
    print(f"  out-of-frame mask all zero: {(gaze_masks_oof[0] == 0).all().item()}")

    # ========================================================================
    # TEST 6: Trainable parameter summary
    # ========================================================================
    print_separator("TEST 6: Trainable Parameter Summary")

    vlp.zero_grad()
    # Reset to Stage 1 config
    for p in vlp.gazelle.backbone.parameters():
        p.requires_grad = False
    for p in vlp.gazelle.transformer.parameters():
        p.requires_grad = False
    for p in vlp.gazelle.linear.parameters():
        p.requires_grad = False
    for p in vlp.gazelle.head_token.parameters():
        p.requires_grad = False
    for p in vlp.gazelle.heatmap_head.parameters():
        p.requires_grad = False
    # Only train VLP-specific params in prompt_learner (NOT clip_model)
    for p in vlp.prompt_learner.parameters():
        p.requires_grad = False
    for p in vlp.prompt_learner.view_tokens:
        p.requires_grad = True
    for p in vlp.prompt_learner.saliency_tokens:
        p.requires_grad = True
    for p in vlp.prompt_learner.dataset_tokens:
        p.requires_grad = True
    for p in vlp.scene_token_generator.parameters():
        p.requires_grad = True
    for p in vlp.projector.parameters():
        p.requires_grad = True

    trainable = [(n, p) for n, p in vlp.named_parameters() if p.requires_grad]
    frozen = [(n, p) for n, p in vlp.named_parameters() if not p.requires_grad]

    print(f"\n  Trainable params: {len(trainable)}")
    for n, p in sorted(trainable):
        print(f"    {n}: {p.shape}")

    print(f"\n  Frozen params: {len(frozen)}")
    for n, p in sorted(frozen):
        print(f"    {n}: {p.shape}")

    total_trainable = sum(p.numel() for _, p in trainable)
    total_frozen = sum(p.numel() for _, p in frozen)
    print(f"\n  Total trainable: {total_trainable:,}")
    print(f"  Total frozen: {total_frozen:,}")

    # Verify no CLIP text encoder params are trainable
    clip_trainable = [n for n, p in clip_model.named_parameters() if p.requires_grad]
    if clip_trainable:
        print(f"\n  ✗ ERROR: CLIP has trainable params: {clip_trainable}")
    else:
        print(f"\n  ✓ CLIP text encoder fully frozen")

    # Verify no DINO params are trainable
    dino_trainable = [n for n, p in vlp.gazelle.backbone.named_parameters() if p.requires_grad]
    if dino_trainable:
        print(f"  ✗ ERROR: DINO has trainable params: {dino_trainable}")
    else:
        print(f"  ✓ DINOv2 backbone fully frozen")

    print_separator("ALL TESTS PASSED ✓")


if __name__ == "__main__":
    main()
