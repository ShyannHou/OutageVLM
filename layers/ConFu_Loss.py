import torch
import torch.nn as nn
import torch.nn.functional as F


class ConFuLoss(nn.Module):
    """
    Contrastive Fusion loss for three modalities:
      mod1 = TS patch embeddings (mean-pooled from SRS output)
      mod2 = CLIP vision embeddings
      mod3 = CLIP text embeddings

    Combines pairwise InfoNCE losses with higher-order losses
    computed on fused (concatenated) modality pairs.

    Args:
        ts_dim:     dimension of TS modality input (d_model)
        vlm_dim:    dimension of CLIP vision/text embeddings (hidden_size)
        embed_dim:  shared projection space dimension
        lambda_:    weight for higher-order terms (0 = pairwise only)
        temperature: InfoNCE temperature
    """

    def __init__(self, ts_dim: int, vlm_dim: int, embed_dim: int = 128,
                 lambda_: float = 0.5, temperature: float = 0.07):
        super().__init__()
        self.lambda_ = lambda_
        self.temperature = temperature

        # Projection heads into shared space
        self.proj_ts = nn.Linear(ts_dim, embed_dim)
        self.proj_vis = nn.Linear(vlm_dim, embed_dim)
        self.proj_txt = nn.Linear(vlm_dim, embed_dim)

        # Fusion heads for higher-order terms (MLP: in_dim → embed_dim)
        self.fuse_ts_vis = nn.Sequential(
            nn.Linear(ts_dim + vlm_dim, embed_dim), nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )
        self.fuse_ts_txt = nn.Sequential(
            nn.Linear(ts_dim + vlm_dim, embed_dim), nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )
        self.fuse_vis_txt = nn.Sequential(
            nn.Linear(vlm_dim + vlm_dim, embed_dim), nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )

    def _cl(self, a, b):
        """Symmetric InfoNCE between two normalized [B, D] tensors."""
        logits = a @ b.t() / self.temperature
        labels = torch.arange(logits.size(0), device=a.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2

    def forward(self, ts_emb, vis_emb, txt_emb):
        """
        Args:
            ts_emb:  [B, ts_dim]   — TS mean-pooled patch embedding
            vis_emb: [B, vlm_dim]  — CLIP vision embedding
            txt_emb: [B, vlm_dim]  — CLIP text embedding
        Returns:
            scalar contrastive loss
        """
        # Project and normalise
        e1 = F.normalize(self.proj_ts(ts_emb), dim=-1)
        e2 = F.normalize(self.proj_vis(vis_emb), dim=-1)
        e3 = F.normalize(self.proj_txt(txt_emb), dim=-1)

        # Pairwise losses
        cl12 = self._cl(e1, e2)
        cl23 = self._cl(e2, e3)
        cl31 = self._cl(e3, e1)
        pairwise = (cl12 + cl23 + cl31) / 3

        if self.lambda_ == 0.0:
            return pairwise

        # Higher-order: fused pair vs. third modality
        f12 = F.normalize(self.fuse_ts_vis(torch.cat([ts_emb, vis_emb], dim=-1)), dim=-1)
        f13 = F.normalize(self.fuse_ts_txt(torch.cat([ts_emb, txt_emb], dim=-1)), dim=-1)
        f23 = F.normalize(self.fuse_vis_txt(torch.cat([vis_emb, txt_emb], dim=-1)), dim=-1)

        clf1 = self._cl(f12, e3)   # (TS+vis) vs text
        clf2 = self._cl(f13, e2)   # (TS+txt) vs vis
        clf3 = self._cl(f23, e1)   # (vis+txt) vs TS
        higher = (clf1 + clf2 + clf3) / 3

        return (1 - self.lambda_) * pairwise + self.lambda_ * higher
