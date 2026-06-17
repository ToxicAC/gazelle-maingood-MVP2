"""
Stage 1 VLP Training — CoOp/MVP style.

Frozen: DINOv2 backbone, CLIP text encoder parameters.
Trainable: bias tokens (view/saliency/dataset), scene token generator,
           visual/text projectors, logit_scale.

Loss: L = L_global_bias + λ_clean*L_global_clean + λ_local*L_local
           + λ_orth*L_orth + λ_norm*L_norm

No teacher decoder, no heatmap BCE, no KD, no Gazelle decoder training.
"""

import argparse
import csv
from datetime import datetime
import json
import os
import random
import numpy as np
import torch

import clip
from gazelle.model import get_gazelle_model
from gazelle.dataloader import GazeDataset, collate_fn
from gazelle.vlp_gazelle import GazeLLE_VLP
from gazelle.vlp_prompts import Stage1AlignLoss


def parse_args():
    p = argparse.ArgumentParser(description="VLP Stage 1 Training")
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--backbone_model", type=str, default="gazelle_dinov2_vitb14")
    p.add_argument("--clip_model", type=str, default="ViT-B/32")
    p.add_argument("--image_size", type=int, default=448)
    p.add_argument("--align_dim", type=int, default=256)
    p.add_argument("--num_scene_tokens", type=int, default=4)
    p.add_argument("--num_head_tokens", type=int, default=2)
    p.add_argument("--num_gaze_tokens", type=int, default=2)
    p.add_argument("--num_view_tokens", type=int, default=2)
    p.add_argument("--num_saliency_tokens", type=int, default=2)
    p.add_argument("--num_dataset_tokens", type=int, default=2)
    p.add_argument("--lambda_clean", type=float, default=0.2)
    p.add_argument("--lambda_local", type=float, default=1.0)
    p.add_argument("--lambda_orth", type=float, default=0.1)
    p.add_argument("--lambda_norm", type=float, default=1e-4)
    p.add_argument("--tau", type=float, default=0.07)
    p.add_argument("--gaze_sigma", type=float, default=3.0)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--output_dir", type=str, default="./experiments")
    p.add_argument("--use_amp", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_workers", type=int, default=4)
    p.add_argument("--log_iter", type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Experiment directory
    exp_dir = os.path.join(args.output_dir, "vlp_stage1", datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(exp_dir, exist_ok=True)
    with open(os.path.join(exp_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # CSV log
    log_file = open(os.path.join(exp_dir, "log.csv"), "w", newline="")
    log_writer = None

    # Load CLIP
    print(f"Loading CLIP {args.clip_model}...")
    clip_model, _ = clip.load(args.clip_model, device=device)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad = False
    clip_dim = clip_model.token_embedding.weight.shape[1]
    print(f"  CLIP dim: {clip_dim}")

    # Load GazeLLE
    print(f"Loading GazeLLE {args.backbone_model}...")
    gazelle, transform = get_gazelle_model(args.backbone_model)
    gazelle.to(device)
    dino_dim = gazelle.backbone.get_dimension()
    print(f"  DINO dim: {dino_dim}, patch grid: {gazelle.featmap_h}x{gazelle.featmap_w}")

    # Freeze DINOv2 and Gazelle decoder
    for p in gazelle.backbone.parameters():
        p.requires_grad = False
    for p in gazelle.linear.parameters():
        p.requires_grad = False
    for p in gazelle.head_token.parameters():
        p.requires_grad = False
    for p in gazelle.transformer.parameters():
        p.requires_grad = False
    for p in gazelle.heatmap_head.parameters():
        p.requires_grad = False
    if gazelle.inout:
        for p in gazelle.inout_token.parameters():
            p.requires_grad = False
        for p in gazelle.inout_head.parameters():
            p.requires_grad = False

    # Build VLP model
    vlp = GazeLLE_VLP(
        gazelle=gazelle,
        clip_model=clip_model,
        dino_dim=dino_dim,
        clip_dim=clip_dim,
        align_dim=args.align_dim,
        num_head_tokens=args.num_head_tokens,
        num_gaze_tokens=args.num_gaze_tokens,
        num_scene_tokens=args.num_scene_tokens,
        num_view_tokens=args.num_view_tokens,
        num_saliency_tokens=args.num_saliency_tokens,
        num_dataset_tokens=args.num_dataset_tokens,
        gaze_sigma=args.gaze_sigma,
    ).to(device)

    # Print trainable parameters
    print("\n=== Trainable Parameters (Stage 1) ===")
    trainable_params = []
    for name, p in vlp.named_parameters():
        if p.requires_grad:
            trainable_params.append((name, p))
            print(f"  {name}: {p.shape}")
    total_trainable = sum(p.numel() for _, p in trainable_params)
    print(f"Total trainable: {len(trainable_params)} params, {total_trainable:,} elements")

    # Verify frozen
    print("\n=== Frozen Verification ===")
    dino_frozen = all(not p.requires_grad for p in gazelle.backbone.parameters())
    clip_frozen = all(not p.requires_grad for p in clip_model.parameters())
    decoder_frozen = all(not p.requires_grad for p in gazelle.transformer.parameters())
    print(f"  DINOv2 backbone: {'FROZEN' if dino_frozen else 'WARNING: NOT FROZEN'}")
    print(f"  CLIP text encoder: {'FROZEN' if clip_frozen else 'WARNING: NOT FROZEN'}")
    print(f"  Gazelle decoder: {'FROZEN' if decoder_frozen else 'WARNING: NOT FROZEN'}")

    # Optimizer — only Stage 1 trainable params
    optimizer = torch.optim.Adam(
        [p for _, p in trainable_params],
        lr=args.lr,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-7)

    # Loss
    loss_fn = Stage1AlignLoss(
        tau=args.tau, lambda_clean=args.lambda_clean,
        lambda_local=args.lambda_local, lambda_orth=args.lambda_orth,
        lambda_norm=args.lambda_norm, gaze_sigma=args.gaze_sigma,
    )

    # Dataset
    print(f"\nLoading data from {args.data_path}...")
    train_dataset = GazeDataset("gazefollow", args.data_path, "train", transform)
    train_dl = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=args.n_workers,
    )

    # AMP
    scaler = torch.amp.GradScaler("cuda", enabled=args.use_amp)

    # Training loop
    best_gap = -1.0
    best_epoch = None

    for epoch in range(args.epochs):
        vlp.train()
        gazelle.eval()  # backbone + decoder always eval

        epoch_losses = {k: 0.0 for k in ["L_total", "L_global_bias", "L_global_clean", "L_local", "L_orth", "L_norm"]}
        pos_sims, neg_sims = [], []
        first_iter = True

        for cur_iter, batch in enumerate(train_dl):
            imgs, bboxes, gazex, gazey, inout, heights, widths, heatmaps = batch
            imgs = imgs.to(device)
            gazex_t = torch.tensor([g[0] for g in gazex], device=device, dtype=torch.float32)
            gazey_t = torch.tensor([g[0] for g in gazey], device=device, dtype=torch.float32)
            inout_t = torch.tensor([float(x) for x in inout], device=device, dtype=torch.float32)

            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=args.use_amp):
                out = vlp.forward_stage1(
                    images=imgs, bboxes=[[b] for b in bboxes],
                    gazex=gazex_t, gazey=gazey_t, inout=inout_t,
                )

                losses = loss_fn(
                    visual_aligned=out["visual_aligned"],
                    text_bias_aligned=out["text_bias_aligned"],
                    text_clean_aligned=out["text_clean_aligned"],
                    visual_patches=out["dino_patches"],
                    head_text_feat=out["head_text_feat"],
                    gaze_text_feat=out["gaze_text_feat"],
                    bias_tokens=out["bias_tokens"],
                    bboxes=torch.tensor(bboxes, device=device, dtype=torch.float32),
                    gazex=gazex_t, gazey=gazey_t, inout=inout_t,
                    patch_h=vlp.patch_h, patch_w=vlp.patch_w,
                    visual_proj=vlp.projector.visual_proj,
                    logit_scale=out["logit_scale"],
                )

            scaler.scale(losses["L_total"]).backward()

            # Gradient check on first iteration
            if first_iter:
                first_iter = False
                print(f"\n--- Gradient Check (Epoch {epoch}, Iter 0) ---")
                for name in ["view_tokens", "saliency_tokens", "dataset_tokens"]:
                    param = getattr(vlp.prompt_learner, name)
                    print(f"  {name}.grad: {'OK' if param.grad is not None and param.grad.abs().sum() > 0 else 'ZERO/None'}")
                sg = vlp.scene_token_generator.proj[-1].weight.grad
                print(f"  scene_token_generator last layer grad: {'OK' if sg is not None and sg.abs().sum() > 0 else 'ZERO/None'}")
                vp = vlp.projector.visual_proj[0].weight.grad
                tp = vlp.projector.text_proj[0].weight.grad
                print(f"  visual_proj grad: {'OK' if vp is not None and vp.abs().sum() > 0 else 'ZERO/None'}")
                print(f"  text_proj grad: {'OK' if tp is not None and tp.abs().sum() > 0 else 'ZERO/None'}")
                dino_g = gazelle.backbone.model.blocks[0].attn.qkv.weight.grad
                clip_g = clip_model.transformer.resblocks[0].attn.in_proj_weight.grad
                print(f"  DINOv2 block0 grad: {'None (correct)' if dino_g is None else 'WARNING: NOT None'}")
                print(f"  CLIP transformer block0 grad: {'None (correct)' if clip_g is None else 'WARNING: NOT None'}")
                if any(getattr(vlp.prompt_learner, n).grad is None for n in ["view_tokens", "saliency_tokens", "dataset_tokens"]):
                    print("  ERROR: bias tokens have None gradient! Check torch.no_grad()/detach()/encode_text usage.")

            scaler.step(optimizer)
            scaler.update()

            # Diagnostics
            with torch.no_grad():
                v = torch.nn.functional.normalize(out["visual_aligned"], dim=-1)
                t = torch.nn.functional.normalize(out["text_bias_aligned"], dim=-1)
                sim = v @ t.t()
                pos_sim = sim.diag().mean().item()
                neg_sim = sim[~torch.eye(sim.shape[0], dtype=torch.bool, device=device)].mean().item()
                pos_sims.append(pos_sim)
                neg_sims.append(neg_sim)

            for k in epoch_losses:
                epoch_losses[k] += losses[k].item()

            if cur_iter % args.log_iter == 0:
                row = {"epoch": epoch, "iter": cur_iter}
                for k, v in losses.items():
                    row[k] = v.item()
                row["pos_sim"] = pos_sim
                row["neg_sim"] = neg_sim
                if log_writer is None:
                    log_writer = csv.DictWriter(log_file, fieldnames=row.keys())
                    log_writer.writeheader()
                log_writer.writerow(row)
                log_file.flush()
                print(f"TRAIN E{epoch} I{cur_iter}: L={losses['L_total'].item():.4f} "
                      f"bias={losses['L_global_bias'].item():.4f} clean={losses['L_global_clean'].item():.4f} "
                      f"local={losses['L_local'].item():.4f} orth={losses['L_orth'].item():.4f} "
                      f"pos={pos_sim:.4f} neg={neg_sim:.4f}")

        scheduler.step()

        n = len(train_dl)
        print(f"\n=== Epoch {epoch} Summary ===")
        for k, v in epoch_losses.items():
            print(f"  {k}: {v/n:.6f}")
        gap = np.mean(pos_sims) - np.mean(neg_sims)
        print(f"  pos_sim: {np.mean(pos_sims):.4f}, neg_sim: {np.mean(neg_sims):.4f}, gap: {gap:.4f}")
        print(f"  logit_scale: {vlp.logit_scale.item():.4f} (temp={1.0/vlp.logit_scale.exp().item():.4f})")

        # Bias token diagnostics
        with torch.no_grad():
            for name in ["view_tokens", "saliency_tokens", "dataset_tokens"]:
                t = getattr(vlp.prompt_learner, name)
                print(f"  {name} norm: {t.norm(dim=-1).mean().item():.6f}")
            v = torch.nn.functional.normalize(vlp.prompt_learner.view_tokens, dim=-1)
            s = torch.nn.functional.normalize(vlp.prompt_learner.saliency_tokens, dim=-1)
            d = torch.nn.functional.normalize(vlp.prompt_learner.dataset_tokens, dim=-1)
            print(f"  view-saliency cos: {(v @ s.t()).abs().mean().item():.6f}")
            print(f"  view-dataset cos: {(v @ d.t()).abs().mean().item():.6f}")
            print(f"  saliency-dataset cos: {(s @ d.t()).abs().mean().item():.6f}")

        # Save checkpoints
        ckpt = {
            "vlp_state_dict": vlp.get_vlp_state_dict(),
            "gazelle_state_dict": vlp.get_gazelle_state_dict(include_backbone=True),
            "epoch": epoch,
            "args": vars(args),
            "prompt_template_bias": (
                "A person [HEAD] is located in the scene [SCENE] "
                "under view bias [VIEW] under saliency bias [SALIENCY] "
                "under dataset bias [DATASET] is observing target [GAZE] ."
            ),
            "prompt_template_clean": (
                "A person [HEAD] is located in the scene [SCENE] "
                "is observing target [GAZE] ."
            ),
        }
        torch.save(ckpt, os.path.join(exp_dir, "stage1_last.pt"))

        if gap > best_gap:
            best_gap = gap
            best_epoch = epoch
            torch.save(ckpt, os.path.join(exp_dir, "stage1_best.pt"))
            print(f"  ** New best gap={gap:.4f}")

    # Metadata
    metadata = {
        "clip_model": args.clip_model,
        "backbone_model": args.backbone_model,
        "align_dim": args.align_dim,
        "num_scene_tokens": args.num_scene_tokens,
        "num_head_tokens": args.num_head_tokens,
        "num_gaze_tokens": args.num_gaze_tokens,
        "num_view_tokens": args.num_view_tokens,
        "num_saliency_tokens": args.num_saliency_tokens,
        "num_dataset_tokens": args.num_dataset_tokens,
        "lambda_clean": args.lambda_clean,
        "lambda_local": args.lambda_local,
        "lambda_orth": args.lambda_orth,
        "lambda_norm": args.lambda_norm,
        "tau": args.tau,
        "gaze_sigma": args.gaze_sigma,
        "data_path": args.data_path,
        "best_epoch": best_epoch,
        "best_gap": best_gap,
    }
    with open(os.path.join(exp_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    log_file.close()
    print(f"\nTraining complete. Best gap={best_gap:.4f} at epoch {best_epoch}")
    print(f"Best: {os.path.join(exp_dir, 'stage1_best.pt')}")
    print(f"Last: {os.path.join(exp_dir, 'stage1_last.pt')}")


if __name__ == "__main__":
    main()
