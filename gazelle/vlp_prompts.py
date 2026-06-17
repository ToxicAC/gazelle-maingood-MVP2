"""
Stage 1 VLP modules — CoOp/MVP/CLIP-ReID style.

Architecture:
  Fixed text token embeddings (buffer) + soft token embeddings (learnable/deterministic)
  are concatenated into a full prompt, then passed through the FROZEN but GRADABLE
  CLIP text transformer. The CLIP transformer parameters are frozen (requires_grad=False),
  but the forward pass does NOT use torch.no_grad(), so gradients flow back to the
  soft token embeddings.

Token types:
  - HEAD_TOKENS:  deterministic, from head bbox coordinates (NOT learnable)
  - GAZE_TOKENS:  deterministic, from gaze point coordinates (NOT learnable)
  - SCENE_TOKENS: image-conditioned, from DINO features (trainable generator)
  - VIEW_TOKENS:  learnable bias (nn.Parameter, Stage 1 only)
  - SALIENCY_TOKENS: learnable bias (nn.Parameter, Stage 1 only)
  - DATASET_TOKENS:  learnable bias (nn.Parameter, Stage 1 only)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import clip


# ===================================================================
# FrozenCLIPTextEncoder
# ===================================================================
class FrozenCLIPTextEncoder(nn.Module):
    """
    Frozen CLIP text encoder that accepts pre-built prompt embeddings.

    Unlike clip.encode_text(), this accepts arbitrary prompt_embeddings
    (with soft tokens already inserted), so gradients can flow back to
    the soft tokens through the frozen transformer.

    All CLIP parameters are frozen, but forward() does NOT use
    torch.no_grad() — the computation graph is preserved.
    """

    def __init__(self, clip_model: nn.Module):
        super().__init__()
        # Borrow CLIP's text encoder components (they stay frozen)
        self.token_embedding = clip_model.token_embedding
        self.positional_embedding = clip_model.positional_embedding
        self.transformer = clip_model.transformer
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

        # Freeze everything
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, prompt_embeddings: torch.Tensor, eot_positions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            prompt_embeddings: [B, L, D] prompt embeddings (fixed + soft tokens concatenated).
                               Must have requires_grad=True for soft tokens.
            eot_positions: [B] index of the EOT token in each sequence.
        Returns:
            text_features: [B, D] projected text features (EOT token @ text_projection).
        """
        # Cast to CLIP's internal dtype (may be fp16)
        x = prompt_embeddings.type(self.dtype)  # [B, L, D]
        L = x.shape[1]

        # Add positional embedding (slice to match sequence length)
        x = x + self.positional_embedding[:L, :].type(self.dtype)

        # Handle causal attention mask — CLIP's mask is [77, 77], slice to [L, L]
        orig_mask = self.transformer.resblocks[0].attn_mask
        if orig_mask is not None and orig_mask.shape[0] != L:
            new_mask = orig_mask[:L, :L].to(x.device)
            for block in self.transformer.resblocks:
                block.attn_mask = new_mask

        x = x.permute(1, 0, 2)  # [B, L, D] -> [L, B, D]
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # [L, B, D] -> [B, L, D]

        # Restore original mask
        if orig_mask is not None and orig_mask.shape[0] != L:
            for block in self.transformer.resblocks:
                block.attn_mask = orig_mask

        x = self.ln_final(x).type(self.dtype)

        # EOT pooling — take the feature at the EOT position
        B = x.shape[0]
        x = x[torch.arange(B, device=x.device), eot_positions]  # [B, D]
        x = x @ self.text_projection  # [B, D]
        return x.float()


# ===================================================================
# FixedCoordTokenEncoder
# ===================================================================
class FixedCoordTokenEncoder(nn.Module):
    """
    Generates deterministic token embeddings from normalized coordinates.
    NO trainable parameters. NO MLP. NO Fourier + trainable layer.

    Method: expand coordinate values directly, repeat/pad/truncate to clip_dim.

    HEAD_TOKENS and GAZE_TOKENS are annotation-conditioned deterministic tokens.
    They provide structural anchors, NOT learnable representations.
    """

    def __init__(self, num_tokens: int, clip_dim: int):
        super().__init__()
        self.num_tokens = num_tokens
        self.clip_dim = clip_dim

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Args:
            coords: [B, C] where C is the number of coordinate values.
                    For head: C=8 → [x1,y1,x2,y2,cx,cy,w,h]
                    For gaze: C=5 → [gx,gy,1-gx,1-gy,gx*gy]
        Returns:
            tokens: [B, num_tokens, clip_dim] deterministic embeddings.
        """
        B, C = coords.shape
        # Expand: [B, C] -> [B, num_tokens, clip_dim]
        # Each token gets a different slice of the repeated coords
        # Simple deterministic expansion: tile coords to fill clip_dim
        repeats = (self.clip_dim + C - 1) // C  # how many times to repeat
        expanded = coords.unsqueeze(1).repeat(1, self.num_tokens, repeats)  # [B, N, C*repeats]
        expanded = expanded[:, :, :self.clip_dim]  # [B, N, clip_dim]

        # Add positional variation across tokens using fixed sinusoidal offset
        if self.num_tokens > 1:
            positions = torch.arange(self.num_tokens, dtype=torch.float32, device=coords.device)
            freq = torch.exp(torch.arange(0, self.clip_dim // 2, dtype=torch.float32, device=coords.device)
                             * -(torch.log(torch.tensor(10000.0)) / (self.clip_dim // 2)))
            angles = positions.unsqueeze(1) * freq.unsqueeze(0)  # [N, D//2]
            pos_enc = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # [N, D]
            pos_enc = pos_enc.unsqueeze(0).expand(B, -1, -1)  # [B, N, D]
            expanded = expanded + pos_enc

        return expanded  # [B, num_tokens, clip_dim]


# ===================================================================
# ImageConditionedSceneTokens
# ===================================================================
class ImageConditionedSceneTokens(nn.Module):
    """
    Generates SCENE_TOKENS from frozen DINOv2 patch tokens.

    DINO patch tokens = visual dense scene representation.
    SCENE tokens = text-side compressed scene condition.
    They inject current image context into the text prompt.

    Not a bias token — kept across Stage 1 and Stage 2.
    """

    def __init__(self, dino_dim: int, clip_dim: int, num_scene_tokens: int):
        super().__init__()
        self.num_scene_tokens = num_scene_tokens
        self.clip_dim = clip_dim
        self.norm = nn.LayerNorm(dino_dim)
        self.proj = nn.Sequential(
            nn.Linear(dino_dim, clip_dim * num_scene_tokens),
            nn.GELU(),
            nn.Linear(clip_dim * num_scene_tokens, clip_dim * num_scene_tokens),
        )

    def forward(self, dino_patch_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            dino_patch_tokens: [B, H*W, dino_dim] from frozen DINOv2
        Returns:
            scene_tokens: [B, num_scene_tokens, clip_dim]
        """
        pooled = dino_patch_tokens.mean(dim=1)  # [B, dino_dim]
        pooled = self.norm(pooled)
        out = self.proj(pooled)  # [B, clip_dim * num_scene_tokens]
        return out.reshape(-1, self.num_scene_tokens, self.clip_dim)


# ===================================================================
# DinoClipProjector
# ===================================================================
class DinoClipProjector(nn.Module):
    """
    Projects DINO visual features and CLIP text features to a shared
    alignment dimension for computing alignment losses.
    """

    def __init__(self, dino_dim: int, clip_dim: int, align_dim: int):
        super().__init__()
        self.visual_proj = nn.Sequential(
            nn.Linear(dino_dim, align_dim),
            nn.LayerNorm(align_dim),
            nn.GELU(),
            nn.Linear(align_dim, align_dim),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(clip_dim, align_dim),
            nn.LayerNorm(align_dim),
            nn.GELU(),
            nn.Linear(align_dim, align_dim),
        )

    def forward(self, visual_feat: torch.Tensor, text_feat: torch.Tensor):
        """
        Args:
            visual_feat: [B, dino_dim]
            text_feat: [B, clip_dim]
        Returns:
            (visual_aligned, text_aligned): both [B, align_dim]
        """
        return self.visual_proj(visual_feat), self.text_proj(text_feat)


# ===================================================================
# GazeVLPromptLearner
# ===================================================================
class GazeVLPromptLearner(nn.Module):
    """
    CoOp/MVP-style prompt learner for gaze VLP.

    Constructs prompt embeddings by concatenating:
      fixed text token embeddings (buffer) + soft token embeddings (learnable/deterministic)

    The full prompt is then sent through the frozen-but-gradable CLIP text encoder.

    Biased prompt:
      "A person [HEAD] is located in the scene [SCENE]
       under view bias [VIEW] under saliency bias [SALIENCY]
       under dataset bias [DATASET] is observing target [GAZE] ."

    Clean prompt:
      "A person [HEAD] is located in the scene [SCENE]
       is observing target [GAZE] ."
    """

    def __init__(
        self,
        clip_model: nn.Module,
        num_head_tokens: int = 2,
        num_gaze_tokens: int = 2,
        num_scene_tokens: int = 4,
        num_view_tokens: int = 2,
        num_saliency_tokens: int = 2,
        num_dataset_tokens: int = 2,
    ):
        super().__init__()
        clip_dim = clip_model.token_embedding.weight.shape[1]  # 512
        self.clip_dim = clip_dim
        self.context_length = 77

        # Learnable bias tokens (Stage 1 learns these)
        self.view_tokens = nn.Parameter(torch.randn(num_view_tokens, clip_dim) * 0.02)
        self.saliency_tokens = nn.Parameter(torch.randn(num_saliency_tokens, clip_dim) * 0.02)
        self.dataset_tokens = nn.Parameter(torch.randn(num_dataset_tokens, clip_dim) * 0.02)

        # Pre-tokenize fixed text segments and cache their TOKEN EMBEDDINGS as buffers
        # (NOT final text features — just the embedding lookups)
        self._cache_fixed_embeddings(clip_model)

        # Track token counts for building prompts
        self.num_head_tokens = num_head_tokens
        self.num_gaze_tokens = num_gaze_tokens
        self.num_scene_tokens = num_scene_tokens
        self.num_view_tokens = num_view_tokens
        self.num_saliency_tokens = num_saliency_tokens
        self.num_dataset_tokens = num_dataset_tokens

    @torch.no_grad()
    def _cache_fixed_embeddings(self, clip_model):
        """
        Tokenize fixed text segments and cache their CLIP token embeddings.
        These are buffers — they don't change during training.
        We cache TOKEN EMBEDDINGS (before transformer), not text features.
        """
        device = next(clip_model.parameters()).device

        # Biased prompt segments (between soft token placeholders)
        # Structure: seg0 [HEAD] seg1 [SCENE] seg2 [VIEW] seg3 [SALIENCY] seg4 [DATASET] seg5 [GAZE] seg6
        biased_segments_text = [
            "A person ",                   # 0
            " is located in the scene ",   # 1
            " under view bias ",           # 2
            " under saliency bias ",       # 3
            " under dataset bias ",        # 4
            " is observing target ",       # 5
            " .",                          # 6
        ]

        # Clean prompt segments
        # Structure: seg0 [HEAD] seg1 [SCENE] seg2 [GAZE] seg3
        clean_segments_text = [
            "A person ",                   # 0
            " is located in the scene ",   # 1
            " is observing target ",       # 2
            " .",                          # 3
        ]

        def tokenize_and_embed(text):
            tokens = clip.tokenize(text, truncate=True).to(device)  # [1, 77]
            embeds = clip_model.token_embedding(tokens).squeeze(0)  # [77, D]
            # Find actual length (non-zero tokens)
            length = (tokens[0] != 0).sum().item()
            return embeds[:length]

        # Cache biased segments as buffers
        for i, seg in enumerate(biased_segments_text):
            self.register_buffer(f"_biased_seg_emb_{i}", tokenize_and_embed(seg))

        # Cache clean segments as buffers
        for i, seg in enumerate(clean_segments_text):
            self.register_buffer(f"_clean_seg_emb_{i}", tokenize_and_embed(seg))

    def _get_biased_seg_embeds(self):
        """Retrieve biased segment embeddings from buffers."""
        return [getattr(self, f"_biased_seg_emb_{i}") for i in range(7)]

    def _get_clean_seg_embeds(self):
        """Retrieve clean segment embeddings from buffers."""
        return [getattr(self, f"_clean_seg_emb_{i}") for i in range(4)]

    def build_prompt_embeddings(
        self,
        mode: str,
        head_tokens: torch.Tensor,
        scene_tokens: torch.Tensor,
        gaze_tokens: torch.Tensor,
    ):
        """
        Build full prompt embeddings by concatenating fixed text + soft tokens.

        Args:
            mode: "bias" or "clean"
            head_tokens: [B, N_head, clip_dim]
            scene_tokens: [B, N_scene, clip_dim]
            gaze_tokens: [B, N_gaze, clip_dim]
        Returns:
            prompt_embeddings: [B, L, clip_dim] — full prompt with gradient graph
            eot_positions: [B] — index of EOT token in each sequence
        """
        B = head_tokens.shape[0]
        device = head_tokens.device

        if mode == "bias":
            seg_embeds = self._get_biased_seg_embeds()
            # seg0 [HEAD] seg1 [SCENE] seg2 [VIEW] seg3 [SALIENCY] seg4 [DATASET] seg5 [GAZE] seg6
            parts_order = [
                ("seg", 0), ("head", None), ("seg", 1), ("scene", None),
                ("seg", 2), ("view", None), ("seg", 3), ("saliency", None),
                ("seg", 4), ("dataset", None), ("seg", 5), ("gaze", None), ("seg", 6),
            ]
        else:
            seg_embeds = self._get_clean_seg_embeds()
            # seg0 [HEAD] seg1 [SCENE] seg2 [GAZE] seg3
            parts_order = [
                ("seg", 0), ("head", None), ("seg", 1), ("scene", None),
                ("seg", 2), ("gaze", None), ("seg", 3),
            ]

        # Build per-sample prompt
        all_prompts = []
        for b in range(B):
            parts = []
            for tag, idx in parts_order:
                if tag == "seg":
                    parts.append(seg_embeds[idx].to(device))
                elif tag == "head":
                    parts.append(head_tokens[b])
                elif tag == "scene":
                    parts.append(scene_tokens[b])
                elif tag == "gaze":
                    parts.append(gaze_tokens[b])
                elif tag == "view":
                    parts.append(self.view_tokens)
                elif tag == "saliency":
                    parts.append(self.saliency_tokens)
                elif tag == "dataset":
                    parts.append(self.dataset_tokens)
            prompt = torch.cat(parts, dim=0)  # [L, clip_dim]
            all_prompts.append(prompt)

        # Pad to same length
        max_len = max(p.shape[0] for p in all_prompts)
        if max_len > self.context_length:
            print(f"WARNING: prompt length {max_len} > context_length {self.context_length}, truncating")
            max_len = self.context_length

        padded = []
        eot_positions = []
        for p in all_prompts:
            L = p.shape[0]
            if L > max_len:
                p = p[:max_len]
                L = max_len
            # EOT is the last real token (before padding)
            eot_pos = L - 1
            if L < max_len:
                pad = torch.zeros(max_len - L, self.clip_dim, device=device, dtype=p.dtype)
                p = torch.cat([p, pad], dim=0)
            padded.append(p)
            eot_positions.append(eot_pos)

        prompt_embeddings = torch.stack(padded, dim=0)  # [B, max_len, clip_dim]
        eot_positions = torch.tensor(eot_positions, device=device, dtype=torch.long)

        return prompt_embeddings, eot_positions


# ===================================================================
# Stage1AlignLoss
# ===================================================================
class Stage1AlignLoss(nn.Module):
    """
    Stage 1 alignment losses for VLP gaze estimation.
    """

    def __init__(self, tau: float = 0.07, lambda_clean: float = 0.2,
                 lambda_local: float = 1.0, lambda_orth: float = 0.1,
                 lambda_norm: float = 1e-4, gaze_sigma: float = 3.0):
        super().__init__()
        self.tau = tau
        self.lambda_clean = lambda_clean
        self.lambda_local = lambda_local
        self.lambda_orth = lambda_orth
        self.lambda_norm = lambda_norm
        self.gaze_sigma = gaze_sigma

    def info_nce(self, visual: torch.Tensor, text: torch.Tensor,
                 logit_scale: torch.Tensor = None) -> torch.Tensor:
        """
        Symmetric InfoNCE loss.
        visual: [B, D], text: [B, D], logit_scale: [1] optional learnable scale
        """
        visual = F.normalize(visual, dim=-1)
        text = F.normalize(text, dim=-1)
        if logit_scale is not None:
            scale = logit_scale.exp().clamp(max=100.0)
        else:
            scale = 1.0 / self.tau
        logits = visual @ text.t() * scale  # [B, B]
        labels = torch.arange(logits.shape[0], device=logits.device)
        loss_v2t = F.cross_entropy(logits, labels)
        loss_t2v = F.cross_entropy(logits.t(), labels)
        return (loss_v2t + loss_t2v) / 2.0

    def local_alignment(
        self,
        visual_patches: torch.Tensor,
        head_tokens_out: torch.Tensor,
        gaze_tokens_out: torch.Tensor,
        bboxes: torch.Tensor,
        gazex: torch.Tensor,
        gazey: torch.Tensor,
        inout: torch.Tensor,
        patch_h: int,
        patch_w: int,
        visual_proj: nn.Module,
    ) -> torch.Tensor:
        """
        Local region–token alignment loss.
        visual_patches: [B, H*W, dino_dim] (from DINO, will be projected)
        head_tokens_out: [B, clip_dim] (text-side head feature)
        gaze_tokens_out: [B, clip_dim] (text-side gaze feature)
        bboxes: [B, 4] normalized
        gazex, gazey: [B] normalized
        inout: [B] 1=in-frame, 0=out-of-frame
        """
        B = visual_patches.shape[0]

        # Project visual patches to alignment space
        visual_flat = visual_patches.reshape(B, -1, visual_patches.shape[-1])  # [B, H*W, dino_dim]
        visual_proj_flat = visual_proj(visual_flat.reshape(-1, visual_patches.shape[-1]))
        visual_proj_patches = visual_proj_flat.reshape(B, patch_h, patch_w, -1)  # [B, H, W, align_dim]
        align_dim = visual_proj_patches.shape[-1]

        # Head mask
        head_masks = make_head_patch_mask(bboxes, patch_h, patch_w)  # [B, H, W]
        head_mask_flat = head_masks.reshape(B, -1)  # [B, H*W]
        head_mask_sum = head_mask_flat.sum(dim=1, keepdim=True).clamp(min=1e-6)
        head_mask_norm = head_mask_flat / head_mask_sum
        # Weighted pool
        head_visual = (visual_proj_patches.reshape(B, -1, align_dim) * head_mask_norm.unsqueeze(-1)).sum(dim=1)
        head_sim = F.cosine_similarity(head_visual, head_tokens_out, dim=-1)
        loss = (1.0 - head_sim).mean()

        # Gaze mask (skip out-of-frame)
        gaze_masks = make_gaze_patch_mask(gazex, gazey, patch_h, patch_w, self.gaze_sigma)
        gaze_mask_flat = gaze_masks.reshape(B, -1)
        gaze_valid = (inout == 1) & (gaze_mask_flat.sum(dim=1) > 0.1)
        if gaze_valid.any():
            gaze_mask_sum = gaze_mask_flat.sum(dim=1, keepdim=True).clamp(min=1e-6)
            gaze_mask_norm = gaze_mask_flat / gaze_mask_sum
            gaze_visual = (visual_proj_patches.reshape(B, -1, align_dim) * gaze_mask_norm.unsqueeze(-1)).sum(dim=1)
            gaze_sim = F.cosine_similarity(gaze_visual, gaze_tokens_out, dim=-1)
            loss = loss + (1.0 - gaze_sim)[gaze_valid].mean()

        return loss

    def orthogonal_loss(self, bias_tokens_list: list) -> torch.Tensor:
        """Orthogonal separation between different bias token groups."""
        if len(bias_tokens_list) < 2:
            return torch.tensor(0.0, device=bias_tokens_list[0].device)
        total = torch.tensor(0.0, device=bias_tokens_list[0].device)
        count = 0
        for i in range(len(bias_tokens_list)):
            for j in range(i + 1, len(bias_tokens_list)):
                a = F.normalize(bias_tokens_list[i], dim=-1)
                b = F.normalize(bias_tokens_list[j], dim=-1)
                total = total + (a @ b.t()).pow(2).mean()
                count += 1
        return total / max(count, 1)

    def norm_constraint(self, bias_tokens_list: list) -> torch.Tensor:
        """L2 norm penalty on bias tokens."""
        total = torch.tensor(0.0, device=bias_tokens_list[0].device)
        for tokens in bias_tokens_list:
            total = total + tokens.norm(dim=-1).mean()
        return total / len(bias_tokens_list)

    def forward(
        self,
        visual_aligned: torch.Tensor,
        text_bias_aligned: torch.Tensor,
        text_clean_aligned: torch.Tensor,
        visual_patches: torch.Tensor,
        head_text_feat: torch.Tensor,
        gaze_text_feat: torch.Tensor,
        bias_tokens: list,
        bboxes: torch.Tensor,
        gazex: torch.Tensor,
        gazey: torch.Tensor,
        inout: torch.Tensor,
        patch_h: int,
        patch_w: int,
        visual_proj: nn.Module,
        logit_scale: torch.Tensor = None,
    ) -> dict:
        """
        Compute all Stage 1 losses.

        Returns dict with all loss components and diagnostics.
        """
        L_global_bias = self.info_nce(visual_aligned, text_bias_aligned, logit_scale)
        L_global_clean = self.info_nce(visual_aligned, text_clean_aligned, logit_scale)
        L_local = self.local_alignment(
            visual_patches, head_text_feat, gaze_text_feat,
            bboxes, gazex, gazey, inout, patch_h, patch_w, visual_proj,
        )
        L_orth = self.orthogonal_loss(bias_tokens)
        L_norm = self.norm_constraint(bias_tokens)

        L_total = L_global_bias + self.lambda_clean * L_global_clean + \
                  self.lambda_local * L_local + self.lambda_orth * L_orth + \
                  self.lambda_norm * L_norm

        return {
            "L_total": L_total,
            "L_global_bias": L_global_bias,
            "L_global_clean": L_global_clean,
            "L_local": L_local,
            "L_orth": L_orth,
            "L_norm": L_norm,
        }


# ===================================================================
# Patch mask utilities
# ===================================================================
def make_head_patch_mask(bboxes: torch.Tensor, patch_h: int, patch_w: int) -> torch.Tensor:
    """
    Args:
        bboxes: [B, 4] normalized (x1, y1, x2, y2)
    Returns:
        masks: [B, patch_h, patch_w]
    """
    B = bboxes.shape[0]
    masks = torch.zeros(B, patch_h, patch_w, device=bboxes.device)
    for b in range(B):
        x1, y1, x2, y2 = bboxes[b]
        px1 = max(0, int(x1.item() * patch_w))
        py1 = max(0, int(y1.item() * patch_h))
        px2 = min(patch_w, max(px1 + 1, int(x2.item() * patch_w)))
        py2 = min(patch_h, max(py1 + 1, int(y2.item() * patch_h)))
        masks[b, py1:py2, px1:px2] = 1.0
    return masks


def make_gaze_patch_mask(gazex: torch.Tensor, gazey: torch.Tensor,
                         patch_h: int, patch_w: int, sigma: float = 3.0) -> torch.Tensor:
    """
    Args:
        gazex, gazey: [B] normalized, negative = out-of-frame
    Returns:
        masks: [B, patch_h, patch_w]
    """
    B = gazex.shape[0]
    masks = torch.zeros(B, patch_h, patch_w, device=gazex.device)
    yy, xx = torch.meshgrid(
        torch.arange(patch_h, device=gazex.device, dtype=torch.float32),
        torch.arange(patch_w, device=gazex.device, dtype=torch.float32),
        indexing='ij',
    )
    for b in range(B):
        gx, gy = gazex[b].item(), gazey[b].item()
        if gx < 0 or gy < 0:
            continue
        cx, cy = gx * patch_w, gy * patch_h
        masks[b] = torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    return masks
