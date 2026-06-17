"""
Stage 2 VLP Training: Gaze decoder training guided by no-bias text features.

Three sub-stages:
  2A: decoder-only adaptation (freeze DINOv2)
  2B: partial DINOv2 + decoder joint tuning
  2C: decoder calibration (freeze DINOv2, short fine-tune)

Loss (2A/2B): L = L_hm + λ_align * L_align_clean + λ_reg * L_reg
Loss (2C):    L = L_hm + small_λ_align * L_align_clean

No teacher decoder, no KD, no heatmap distillation.
Clean text features are training supervision only — never used at inference.
"""

import argparse
import csv
from datetime import datetime
import json
import os
import random
import numpy as np
import torch
import torch.nn as nn

import clip
from gazelle.model import get_gazelle_model
from gazelle.dataloader import GazeDataset, collate_fn
from gazelle.vlp_gazelle import GazeLLE_VLP
from gazelle.vlp_losses import info_nce_loss
from gazelle.utils import gazefollow_auc, gazefollow_l2


def parse_args():
    parser = argparse.ArgumentParser(description="VLP Stage 2 Training")
    # Model
    parser.add_argument("--model", type=str, default="gazelle_dinov2_vitb14")
    parser.add_argument("--clip_model", type=str, default="ViT-B/32")
    parser.add_argument("--stage1_ckpt", type=str, required=True)
    parser.add_argument("--clean_text_feature_path", type=str, default=None,
                        help="Path to exported clean text features (.pt). If not provided, generates online.")
    # Stage 2 mode
    parser.add_argument("--stage2_mode", type=str, default="2a_decoder_only",
                        choices=["2a_decoder_only", "2b_partial_dino", "2c_decoder_calib"])
    parser.add_argument("--unfreeze_last_blocks", type=int, default=1,
                        help="Number of DINOv2 blocks to unfreeze in 2B")
    # Loss
    parser.add_argument("--lambda_align", type=float, default=0.1)
    parser.add_argument("--lambda_reg", type=float, default=0.01)
    # Training
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr_decoder", type=float, default=1e-4)
    parser.add_argument("--lr_dino", type=float, default=1e-5)
    parser.add_argument("--max_epochs", type=int, default=10)
    parser.add_argument("--n_workers", type=int, default=4)
    parser.add_argument("--log_iter", type=int, default=10)
    parser.add_argument("--ckpt_save_dir", type=str, default="./experiments")
    parser.add_argument("--exp_name", type=str, default="vlp_stage2")
    parser.add_argument("--init_ckpt", type=str, default=None,
                        help="Baseline GazeLLE checkpoint for decoder init (used for 2A)")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Stage 2 mode: {args.stage2_mode}")

    # Create experiment directory
    exp_dir = os.path.join(args.ckpt_save_dir, args.exp_name,
                           f"{args.stage2_mode}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}")
    os.makedirs(exp_dir, exist_ok=True)
    with open(os.path.join(exp_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # CSV logging
    log_path = os.path.join(exp_dir, "log.csv")
    log_file = open(log_path, "w", newline="")
    log_writer = None

    # Load CLIP (needed for VLP model construction, frozen)
    print(f"Loading CLIP {args.clip_model}...")
    clip_model, _ = clip.load(args.clip_model, device=device)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad = False
    clip_dim = clip_model.token_embedding.weight.shape[1]

    # Load GazeLLE
    print(f"Loading GazeLLE {args.model}...")
    gazelle, transform = get_gazelle_model(args.model)
    dino_dim = gazelle.backbone.get_dimension()

    # Build VLP model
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
    ).to(device)

    # Load Stage 1 VLP weights
    print(f"Loading Stage 1 checkpoint from {args.stage1_ckpt}...")
    stage1_ckpt = torch.load(args.stage1_ckpt, map_location=device, weights_only=False)
    if "vlp_state_dict" in stage1_ckpt:
        vlp.load_vlp_state_dict(stage1_ckpt["vlp_state_dict"])
    if "gazelle_state_dict" in stage1_ckpt:
        vlp.gazelle.load_gazelle_state_dict(stage1_ckpt["gazelle_state_dict"], include_backbone=True)

    # Optionally load baseline GazeLLE checkpoint for decoder init
    if args.init_ckpt and os.path.exists(args.init_ckpt):
        print(f"Loading baseline GazeLLE checkpoint from {args.init_ckpt}...")
        baseline_sd = torch.load(args.init_ckpt, map_location=device, weights_only=True)
        vlp.gazelle.load_gazelle_state_dict(baseline_sd, include_backbone=False)

    # Freeze VLP prompt learner and scene token generator (Stage 2 doesn't update them)
    for p in vlp.prompt_learner.parameters():
        p.requires_grad = False
    for p in vlp.scene_token_generator.parameters():
        p.requires_grad = False

    # Configure freezing based on stage2_mode
    # First freeze everything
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
    if vlp.gazelle.inout:
        for p in vlp.gazelle.inout_token.parameters():
            p.requires_grad = False
        for p in vlp.gazelle.inout_head.parameters():
            p.requires_grad = False
    for p in vlp.projector.parameters():
        p.requires_grad = False

    if args.stage2_mode == "2a_decoder_only":
        # Unfreeze: decoder, projector
        for p in vlp.gazelle.transformer.parameters():
            p.requires_grad = True
        for p in vlp.gazelle.linear.parameters():
            p.requires_grad = True
        for p in vlp.gazelle.head_token.parameters():
            p.requires_grad = True
        for p in vlp.gazelle.heatmap_head.parameters():
            p.requires_grad = True
        if vlp.gazelle.inout:
            for p in vlp.gazelle.inout_token.parameters():
                p.requires_grad = True
            for p in vlp.gazelle.inout_head.parameters():
                p.requires_grad = True
        for p in vlp.projector.parameters():
            p.requires_grad = True

    elif args.stage2_mode == "2b_partial_dino":
        # Unfreeze: decoder, projector, last N DINO blocks
        for p in vlp.gazelle.transformer.parameters():
            p.requires_grad = True
        for p in vlp.gazelle.linear.parameters():
            p.requires_grad = True
        for p in vlp.gazelle.head_token.parameters():
            p.requires_grad = True
        for p in vlp.gazelle.heatmap_head.parameters():
            p.requires_grad = True
        if vlp.gazelle.inout:
            for p in vlp.gazelle.inout_token.parameters():
                p.requires_grad = True
            for p in vlp.gazelle.inout_head.parameters():
                p.requires_grad = True
        for p in vlp.projector.parameters():
            p.requires_grad = True

        # Unfreeze last N DINO blocks
        num_blocks = len(vlp.gazelle.backbone.model.blocks)
        for i in range(num_blocks - args.unfreeze_last_blocks, num_blocks):
            for p in vlp.gazelle.backbone.model.blocks[i].parameters():
                p.requires_grad = True
        # Also unfreeze DINOv2 norm (usually comes after blocks)
        if hasattr(vlp.gazelle.backbone.model, 'norm'):
            for p in vlp.gazelle.backbone.model.norm.parameters():
                p.requires_grad = True

    elif args.stage2_mode == "2c_decoder_calib":
        # Unfreeze: decoder only (no projector update)
        for p in vlp.gazelle.transformer.parameters():
            p.requires_grad = True
        for p in vlp.gazelle.linear.parameters():
            p.requires_grad = True
        for p in vlp.gazelle.head_token.parameters():
            p.requires_grad = True
        for p in vlp.gazelle.heatmap_head.parameters():
            p.requires_grad = True
        if vlp.gazelle.inout:
            for p in vlp.gazelle.inout_token.parameters():
                p.requires_grad = True
            for p in vlp.gazelle.inout_head.parameters():
                p.requires_grad = True

    # Print trainable parameters
    print("\n=== Trainable Parameters ===")
    trainable_names = []
    for name, p in vlp.named_parameters():
        if p.requires_grad:
            trainable_names.append(name)
    for name in sorted(trainable_names):
        print(f"  {name}")
    print(f"Total trainable: {len(trainable_names)} params, "
          f"{sum(p.numel() for p in vlp.parameters() if p.requires_grad)} elements")

    # Optimizer with param groups
    param_groups = []
    decoder_params = [p for n, p in vlp.named_parameters()
                      if p.requires_grad and "backbone" not in n]
    if decoder_params:
        param_groups.append({"params": decoder_params, "lr": args.lr_decoder, "name": "decoder"})

    if args.stage2_mode == "2b_partial_dino":
        dino_params = [p for n, p in vlp.named_parameters()
                       if p.requires_grad and "backbone" in n]
        if dino_params:
            param_groups.append({"params": dino_params, "lr": args.lr_dino, "name": "dino_blocks"})

    optimizer = torch.optim.Adam(param_groups)

    # Print learning rates
    print("\n=== Learning Rates ===")
    for pg in optimizer.param_groups:
        print(f"  {pg.get('name', 'default')}: {pg['lr']}")

    # Load clean text features
    clean_text_features = None
    if args.clean_text_feature_path and os.path.exists(args.clean_text_feature_path):
        print(f"Loading clean text features from {args.clean_text_feature_path}...")
        clean_text_features = torch.load(args.clean_text_feature_path, map_location=device)
        print(f"  Shape: {clean_text_features.shape}")

    # Dataset
    print(f"\nLoading data from {args.data_path}...")
    train_dataset = GazeDataset("gazefollow", args.data_path, "train", transform)
    train_dl = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=args.n_workers
    )
    val_dataset = GazeDataset("gazefollow", args.data_path, "test", transform)
    val_dl = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=args.n_workers
    )

    # Loss
    hm_loss_fn = nn.BCELoss()

    # Freeze baseline DINO features for L_reg (2A/2B only)
    frozen_dino_feats = {}
    if args.lambda_reg > 0 and args.stage2_mode in ("2a_decoder_only", "2b_partial_dino"):
        print("Pre-computing frozen baseline DINO features for L_reg...")
        vlp.gazelle.backbone.eval()
        with torch.no_grad():
            for idx in range(min(len(train_dataset), 5000)):  # cap for memory
                img, bbox, gx, gy, inout, h, w, hm = train_dataset[idx]
                feat = vlp.gazelle.backbone(img.unsqueeze(0).to(device))
                frozen_dino_feats[idx] = feat.mean(dim=[2, 3]).cpu()
        print(f"  Cached {len(frozen_dino_feats)} features")

    # Training loop
    best_auc = 0.0
    best_epoch = None

    for epoch in range(args.max_epochs):
        vlp.train()
        vlp.gazelle.backbone.eval()  # backbone always eval (except 2B partial)

        epoch_loss_hm = 0
        epoch_loss_align = 0
        epoch_loss_reg = 0
        epoch_loss_total = 0

        for cur_iter, batch in enumerate(train_dl):
            imgs, bboxes, gazex, gazey, inout, heights, widths, heatmaps = batch
            imgs = imgs.to(device)
            heatmaps = heatmaps.to(device)

            # Get clean text features for this batch
            if clean_text_features is not None:
                # Use pre-computed features
                batch_start = cur_iter * args.batch_size
                batch_end = min(batch_start + args.batch_size, clean_text_features.shape[0])
                batch_clean = clean_text_features[batch_start:batch_end].to(device)
            else:
                # Generate online (slower, but works without pre-export)
                with torch.no_grad():
                    gazex_t = torch.tensor([g[0] for g in gazex], device=device, dtype=torch.float32)
                    gazey_t = torch.tensor([g[0] for g in gazey], device=device, dtype=torch.float32)
                    bbox_list = []
                    for b in bboxes:
                        if len(b) > 0 and b[0] is not None:
                            bbox_list.append(b[0])
                        else:
                            bbox_list.append((0.0, 0.0, 1.0, 1.0))
                    bbox_tensor = torch.tensor(bbox_list, device=device, dtype=torch.float32)

                    dino_out = vlp.gazelle.backbone(imgs)
                    dino_patches = dino_out.flatten(2).permute(0, 2, 1)
                    scene_tokens = vlp.scene_token_generator(dino_patches)
                    head_tokens = vlp.head_token_encoder(bbox_tensor)
                    gaze_tokens = vlp.gaze_token_encoder(torch.stack([gazex_t, gazey_t], dim=-1))
                    batch_clean = vlp.prompt_learner.build_clean_prompt_embeddings(
                        head_tokens, gaze_tokens, scene_tokens
                    )

            # Forward
            out = vlp.forward_stage2_train(
                input={"images": imgs, "bboxes": [[b] for b in bboxes]},
                clean_text_features=batch_clean,
            )

            # Heatmap loss
            heatmap_preds = torch.stack(out["heatmap_preds"]).squeeze(dim=1)
            loss_hm = hm_loss_fn(heatmap_preds, heatmaps)

            # Alignment loss
            loss_align = info_nce_loss(out["visual_aligned"], out["clean_text_aligned"])

            # Regularization loss (optional)
            loss_reg = torch.tensor(0.0, device=device)
            if args.lambda_reg > 0 and frozen_dino_feats:
                batch_indices = list(range(cur_iter * args.batch_size,
                                           min((cur_iter + 1) * args.batch_size, len(train_dataset))))
                if all(i in frozen_dino_feats for i in batch_indices):
                    frozen = torch.stack([frozen_dino_feats[i] for i in batch_indices]).to(device)
                    current = out["visual_aligned"]  # already projected
                    # Use a simple L2 between current global feat and frozen
                    # Note: we compare in the projected space, frozen features need projection too
                    # For simplicity, compare raw DINO global features
                    current_dino = out.get("visual_aligned", None)
                    if current_dino is not None:
                        loss_reg = (current_dino.norm(dim=-1).mean() - frozen.norm(dim=-1).mean()).abs()

            # Total loss
            lambda_align = args.lambda_align if args.stage2_mode != "2c_decoder_calib" else 0.05
            loss_total = loss_hm + lambda_align * loss_align + args.lambda_reg * loss_reg

            optimizer.zero_grad()
            loss_total.backward()
            optimizer.step()

            epoch_loss_hm += loss_hm.item()
            epoch_loss_align += loss_align.item()
            epoch_loss_reg += loss_reg.item()
            epoch_loss_total += loss_total.item()

            if cur_iter % args.log_iter == 0:
                row = {
                    "epoch": epoch, "iter": cur_iter,
                    "L_hm": loss_hm.item(),
                    "L_align": loss_align.item(),
                    "L_reg": loss_reg.item(),
                    "L_total": loss_total.item(),
                }
                if log_writer is None:
                    log_writer = csv.DictWriter(log_file, fieldnames=row.keys())
                    log_writer.writeheader()
                log_writer.writerow(row)
                log_file.flush()
                print(f"TRAIN E{epoch} I{cur_iter}: L={loss_total.item():.4f} "
                      f"hm={loss_hm.item():.4f} align={loss_align.item():.4f}")

        n_iter = len(train_dl)
        print(f"\n=== Epoch {epoch} Train ===")
        print(f"  L_hm: {epoch_loss_hm/n_iter:.6f}")
        print(f"  L_align: {epoch_loss_align/n_iter:.6f}")
        print(f"  L_reg: {epoch_loss_reg/n_iter:.6f}")

        # Evaluation
        print("Running evaluation...")
        vlp.eval()
        aucs = []
        avg_l2s = []
        min_l2s = []

        with torch.no_grad():
            for batch in val_dl:
                imgs, bboxes, gazex, gazey, inout, heights, widths = batch
                imgs = imgs.to(device)
                preds = vlp.forward({"images": imgs, "bboxes": bboxes})

                heatmap_preds = preds["heatmap"]
                for i in range(len(heatmap_preds)):
                    for j in range(len(heatmap_preds[i])):
                        auc = gazefollow_auc(heatmap_preds[i][j], gazex[i][j], gazey[i][j], heights[i], widths[i])
                        avg_l2, min_l2 = gazefollow_l2(heatmap_preds[i][j], gazex[i][j], gazey[i][j])
                        aucs.append(auc)
                        avg_l2s.append(avg_l2)
                        min_l2s.append(min_l2)

        epoch_auc = np.mean(aucs)
        epoch_avg_l2 = np.mean(avg_l2s)
        epoch_min_l2 = np.mean(min_l2s)

        print(f"=== Epoch {epoch} Eval ===")
        print(f"  AUC: {epoch_auc:.4f}")
        print(f"  Avg L2: {epoch_avg_l2:.4f}")
        print(f"  Min L2: {epoch_min_l2:.4f}")

        # Log eval
        eval_row = {
            "epoch": epoch,
            "eval/auc": epoch_auc,
            "eval/avg_l2": epoch_avg_l2,
            "eval/min_l2": epoch_min_l2,
        }
        if log_writer is None:
            log_writer = csv.DictWriter(log_file, fieldnames=eval_row.keys())
            log_writer.writeheader()
        log_writer.writerow(eval_row)
        log_file.flush()

        # Save best (by AUC)
        if epoch_auc > best_auc:
            best_auc = epoch_auc
            best_epoch = epoch
            torch.save({
                "gazelle_state_dict": vlp.get_gazelle_state_dict(include_backbone=True),
                "vlp_state_dict": vlp.get_vlp_state_dict(),
                "epoch": epoch,
                "auc": epoch_auc,
                "args": vars(args),
            }, os.path.join(exp_dir, "best.pt"))
            print(f"  ** New best AUC={epoch_auc:.4f}, saved checkpoint")

        # Save last
        torch.save({
            "gazelle_state_dict": vlp.get_gazelle_state_dict(include_backbone=True),
            "vlp_state_dict": vlp.get_vlp_state_dict(),
            "epoch": epoch,
            "args": vars(args),
        }, os.path.join(exp_dir, "last.pt"))

    log_file.close()
    print(f"\nTraining complete. Best AUC={best_auc:.4f} at epoch {best_epoch}")
    print(f"Best checkpoint: {os.path.join(exp_dir, 'best.pt')}")


if __name__ == "__main__":
    main()
