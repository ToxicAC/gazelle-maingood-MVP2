"""
VLP-guided GazeLLE wrapper for Stage 1.

Contains:
  - Original GazeLLE (backbone + decoder, frozen in Stage 1)
  - GazeVLPromptLearner (CoOp-style, soft tokens through frozen CLIP)
  - FrozenCLIPTextEncoder (frozen params, but grad-able forward)
  - FixedCoordTokenEncoder (deterministic HEAD/GAZE tokens)
  - ImageConditionedSceneTokens (DINO → scene tokens)
  - DinoClipProjector (alignment projection)

Inference: pure visual, same interface as original GazeLLE.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gazelle.model import GazeLLE
from gazelle.vlp_prompts import (
    FrozenCLIPTextEncoder,
    FixedCoordTokenEncoder,
    ImageConditionedSceneTokens,
    GazeVLPromptLearner,
    DinoClipProjector,
)


class GazeLLE_VLP(nn.Module):
    def __init__(
        self,
        gazelle: GazeLLE,
        clip_model: nn.Module,
        dino_dim: int,
        clip_dim: int,
        align_dim: int = 256,
        num_head_tokens: int = 2,
        num_gaze_tokens: int = 2,
        num_scene_tokens: int = 4,
        num_view_tokens: int = 2,
        num_saliency_tokens: int = 2,
        num_dataset_tokens: int = 2,
        gaze_sigma: float = 3.0,
    ):
        super().__init__()
        self.gazelle = gazelle
        self.dino_dim = dino_dim
        self.clip_dim = clip_dim
        self.align_dim = align_dim
        self.gaze_sigma = gaze_sigma
        self.patch_h = gazelle.featmap_h
        self.patch_w = gazelle.featmap_w

        # Frozen CLIP text encoder (params frozen, forward grad-able)
        self.clip_text_encoder = FrozenCLIPTextEncoder(clip_model)

        # Deterministic coordinate encoders
        # Head: [x1,y1,x2,y2,cx,cy,w,h] → num_head_tokens × clip_dim
        self.head_token_encoder = FixedCoordTokenEncoder(num_head_tokens, clip_dim)
        # Gaze: [gx,gy,1-gx,1-gy,gx*gy] → num_gaze_tokens × clip_dim
        self.gaze_token_encoder = FixedCoordTokenEncoder(num_gaze_tokens, clip_dim)

        # Scene token generator (trainable)
        self.scene_token_generator = ImageConditionedSceneTokens(dino_dim, clip_dim, num_scene_tokens)

        # Prompt learner (contains bias tokens + prompt building)
        self.prompt_learner = GazeVLPromptLearner(
            clip_model=clip_model,
            num_head_tokens=num_head_tokens,
            num_gaze_tokens=num_gaze_tokens,
            num_scene_tokens=num_scene_tokens,
            num_view_tokens=num_view_tokens,
            num_saliency_tokens=num_saliency_tokens,
            num_dataset_tokens=num_dataset_tokens,
        )

        # Alignment projectors
        self.projector = DinoClipProjector(dino_dim, clip_dim, align_dim)

        # Learnable temperature
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1.0 / 0.07))

    def _extract_dino_features(self, images: torch.Tensor) -> torch.Tensor:
        """Extract DINO patch tokens (frozen backbone)."""
        with torch.no_grad():
            feat_map = self.gazelle.backbone(images)  # [B, dino_dim, H, W]
        B, C, H, W = feat_map.shape
        return feat_map.flatten(2).permute(0, 2, 1)  # [B, H*W, dino_dim]

    def _prepare_head_coords(self, bboxes: list) -> torch.Tensor:
        """
        Convert bboxes to head coordinate tensor.
        bboxes: [[(x1,y1,x2,y2), ...], ...] — first bbox per image
        Returns: [B, 8] — [x1,y1,x2,y2,cx,cy,w,h]
        """
        coords = []
        for bbox_per_img in bboxes:
            if len(bbox_per_img) > 0 and bbox_per_img[0] is not None:
                x1, y1, x2, y2 = bbox_per_img[0]
            else:
                x1, y1, x2, y2 = 0.0, 0.0, 1.0, 1.0
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            w, h = x2 - x1, y2 - y1
            coords.append([x1, y1, x2, y2, cx, cy, w, h])
        return torch.tensor(coords, dtype=torch.float32)

    def _prepare_gaze_coords(self, gazex: torch.Tensor, gazey: torch.Tensor) -> torch.Tensor:
        """
        Convert gaze points to gaze coordinate tensor.
        Returns: [B, 5] — [gx, gy, 1-gx, 1-gy, gx*gy]
        """
        gx = gazex.float()
        gy = gazey.float()
        coords = torch.stack([gx, gy, 1 - gx, 1 - gy, gx * gy], dim=-1)
        return coords

    def forward(self, input: dict) -> dict:
        """Pure visual inference (same as original GazeLLE)."""
        return self.gazelle.forward(input)

    def forward_stage1(
        self,
        images: torch.Tensor,
        bboxes: list,
        gazex: torch.Tensor,
        gazey: torch.Tensor,
        inout: torch.Tensor,
    ) -> dict:
        """
        Stage 1 forward pass.

        Args:
            images: [B, 3, H, W]
            bboxes: [[(x1,y1,x2,y2), ...], ...]
            gazex, gazey: [B] normalized gaze coords
            inout: [B] 1=in-frame, 0=out-of-frame
        Returns:
            dict with losses, features, diagnostics
        """
        device = images.device
        B = images.shape[0]

        # 1. Extract DINO patch tokens (frozen, no grad)
        dino_patches = self._extract_dino_features(images)  # [B, H*W, dino_dim]

        # 2. Generate scene tokens (trainable, grad flows through generator)
        scene_tokens = self.scene_token_generator(dino_patches)  # [B, N_scene, clip_dim]

        # 3. Generate deterministic HEAD tokens
        head_coords = self._prepare_head_coords(bboxes).to(device)  # [B, 8]
        head_tokens = self.head_token_encoder(head_coords)  # [B, N_head, clip_dim]

        # 4. Generate deterministic GAZE tokens
        gaze_coords = self._prepare_gaze_coords(gazex, gazey).to(device)  # [B, 5]
        gaze_tokens = self.gaze_token_encoder(gaze_coords)  # [B, N_gaze, clip_dim]

        # 5. Build bias prompt embeddings and pass through frozen CLIP
        bias_prompt_embeds, bias_eot_pos = self.prompt_learner.build_prompt_embeddings(
            mode="bias", head_tokens=head_tokens,
            scene_tokens=scene_tokens, gaze_tokens=gaze_tokens,
        )
        # bias_prompt_embeds: [B, L, clip_dim] — has grad from soft tokens
        # Pass through frozen CLIP text encoder (no torch.no_grad!)
        text_bias_features = self.clip_text_encoder(bias_prompt_embeds, bias_eot_pos)  # [B, clip_dim]

        # 6. Build clean prompt embeddings and pass through frozen CLIP
        clean_prompt_embeds, clean_eot_pos = self.prompt_learner.build_prompt_embeddings(
            mode="clean", head_tokens=head_tokens,
            scene_tokens=scene_tokens, gaze_tokens=gaze_tokens,
        )
        text_clean_features = self.clip_text_encoder(clean_prompt_embeds, clean_eot_pos)  # [B, clip_dim]

        # 7. Project to alignment space
        visual_global = dino_patches.mean(dim=1)  # [B, dino_dim]
        visual_aligned, text_bias_aligned = self.projector(visual_global, text_bias_features)
        _, text_clean_aligned = self.projector(visual_global, text_clean_features)

        # 8. Get per-token text features for local alignment
        # We need HEAD and GAZE token features from the CLIP output
        # Get full hidden states from CLIP (before EOT pooling)
        with torch.no_grad():
            pass  # we'll extract from the prompt embeddings directly

        # For local alignment, we project the head/gaze token embeddings directly
        # (they're deterministic, so we use the projector's text_proj)
        head_text_feat = self.projector.text_proj(head_tokens.mean(dim=1))  # [B, align_dim]
        gaze_text_feat = self.projector.text_proj(gaze_tokens.mean(dim=1))  # [B, align_dim]

        # 9. Get bias tokens for loss
        bias_tokens = [
            self.prompt_learner.view_tokens,
            self.prompt_learner.saliency_tokens,
            self.prompt_learner.dataset_tokens,
        ]

        return {
            "visual_aligned": visual_aligned,
            "text_bias_aligned": text_bias_aligned,
            "text_clean_aligned": text_clean_aligned,
            "dino_patches": dino_patches,
            "head_text_feat": head_text_feat,
            "gaze_text_feat": gaze_text_feat,
            "bias_tokens": bias_tokens,
            "logit_scale": self.logit_scale,
        }

    def get_vlp_state_dict(self) -> dict:
        """Get Stage 1 trainable state dict."""
        return {
            "prompt_learner": {
                "view_tokens": self.prompt_learner.view_tokens.data,
                "saliency_tokens": self.prompt_learner.saliency_tokens.data,
                "dataset_tokens": self.prompt_learner.dataset_tokens.data,
            },
            "scene_token_generator": self.scene_token_generator.state_dict(),
            "projector": self.projector.state_dict(),
            "logit_scale": self.logit_scale.data,
        }

    def get_gazelle_state_dict(self, include_backbone=False):
        return self.gazelle.get_gazelle_state_dict(include_backbone=include_backbone)
