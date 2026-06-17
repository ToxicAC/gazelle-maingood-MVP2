"""
Export no-bias clean text features for Stage 2 training.

Loads a trained Stage 1 checkpoint, uses the frozen prompt learner and CLIP
text encoder to generate clean (no-bias) text features for each training sample.

The exported features are used as training supervision in Stage 2 — they must
NOT be used at inference time.
"""

import argparse
import os
import torch
import clip
from tqdm import tqdm

from gazelle.model import get_gazelle_model
from gazelle.dataloader import GazeDataset, collate_fn
from gazelle.vlp_gazelle import GazeLLE_VLP


def parse_args():
    parser = argparse.ArgumentParser(description="Export clean text features for Stage 2")
    parser.add_argument("--stage1_ckpt", type=str, required=True, help="Path to Stage 1 checkpoint")
    parser.add_argument("--data_path", type=str, required=True, help="Path to GazeFollow data")
    parser.add_argument("--split", type=str, default="train", help="Data split to export")
    parser.add_argument("--output_path", type=str, default=None, help="Output .pt file path")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_workers", type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load Stage 1 checkpoint
    print(f"Loading Stage 1 checkpoint from {args.stage1_ckpt}...")
    ckpt = torch.load(args.stage1_ckpt, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})

    # Load CLIP
    clip_model_name = ckpt_args.get("clip_model", "ViT-B/32")
    print(f"Loading CLIP {clip_model_name}...")
    clip_model, _ = clip.load(clip_model_name, device=device)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad = False
    clip_dim = clip_model.token_embedding.weight.shape[1]

    # Load GazeLLE
    model_name = ckpt_args.get("model", "gazelle_dinov2_vitb14")
    print(f"Loading GazeLLE {model_name}...")
    gazelle, transform = get_gazelle_model(model_name)
    gazelle.to(device)
    dino_dim = gazelle.backbone.get_dimension()

    # Build VLP model
    vlp = GazeLLE_VLP(
        gazelle=gazelle,
        clip_model=clip_model,
        dino_dim=dino_dim,
        clip_dim=clip_dim,
        align_dim=ckpt_args.get("align_dim", 256),
        num_scene_tokens=ckpt_args.get("num_scene_tokens", 4),
        num_view_tokens=ckpt_args.get("num_view_tokens", 2),
        num_saliency_tokens=ckpt_args.get("num_saliency_tokens", 2),
        num_dataset_tokens=ckpt_args.get("num_dataset_tokens", 2),
        gaze_sigma=ckpt_args.get("gaze_sigma", 3.0),
    ).to(device)

    # Load VLP weights
    if "vlp_state_dict" in ckpt:
        vlp.load_vlp_state_dict(ckpt["vlp_state_dict"])
    print("Loaded VLP weights.")

    # Freeze everything
    vlp.eval()
    for p in vlp.parameters():
        p.requires_grad = False

    # Load dataset
    print(f"Loading {args.split} data from {args.data_path}...")
    dataset = GazeDataset("gazefollow", args.data_path, args.split, transform, in_frame_only=False)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=args.n_workers
    )

    # Export features
    all_features = []
    print(f"Exporting clean text features for {len(dataset)} samples...")

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Exporting"):
            imgs, bboxes, gazex, gazey, inout, heights, widths = batch[:7]
            B = imgs.shape[0]

            # Get DINO features for scene tokens
            imgs = imgs.to(device)
            dino_out = gazelle.backbone(imgs)  # [B, dino_dim, H, W]
            dino_patches = dino_out.flatten(2).permute(0, 2, 1)  # [B, H*W, dino_dim]

            # Generate scene tokens
            scene_tokens = vlp.scene_token_generator(dino_patches)  # [B, num_scene, clip_dim]

            # For each sample, generate clean text features
            for b in range(B):
                bbox = bboxes[b][0] if len(bboxes[b]) > 0 and bboxes[b][0] is not None else (0.0, 0.0, 1.0, 1.0)
                bbox_tensor = torch.tensor([bbox], device=device, dtype=torch.float32)
                gx = gazex[b][0] if isinstance(gazex[b], list) else gazex[b].item()
                gy = gazey[b][0] if isinstance(gazey[b], list) else gazey[b].item()
                gaze_tensor = torch.tensor([[gx, gy]], device=device, dtype=torch.float32)

                # Generate deterministic tokens
                head_tokens = vlp.head_token_encoder(bbox_tensor)  # [1, 4, clip_dim]
                gaze_tokens = vlp.gaze_token_encoder(gaze_tensor)  # [1, 2, clip_dim]
                scene_tok = scene_tokens[b:b+1]  # [1, num_scene, clip_dim]

                # Build clean prompt and get text features
                clean_feat = vlp.prompt_learner.build_clean_prompt_features(
                    head_tokens, gaze_tokens, scene_tok
                )  # [1, clip_dim]
                all_features.append(clean_feat.cpu())

    all_features = torch.cat(all_features, dim=0)  # [N, clip_dim]
    print(f"Exported features shape: {all_features.shape}")

    # Save
    if args.output_path is None:
        args.output_path = os.path.join(args.data_path, f"{args.split}_clean_text_features.pt")
    torch.save(all_features, args.output_path)
    print(f"Saved to {args.output_path}")


if __name__ == "__main__":
    main()
