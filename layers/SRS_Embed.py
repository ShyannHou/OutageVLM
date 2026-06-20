import torch
import torch.nn as nn
from einops import rearrange
import math


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class SRSEmbedding(nn.Module):
    """
    Selective Representation Spaces patch embedding.
    Learns which patches are most informative via a select+reorder view,
    then fuses with the standard stride view using a learnable weight α.

    Input:  x [B, n_vars, seq_len]
    Output: (embedding [B*n_vars, patch_num, d_model], n_vars)
    — same interface as the original PatchEmbedding.
    """

    def __init__(self, d_model, patch_len, stride, seq_len, dropout,
                 hidden_size=64, alpha=2.0, pos=True):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.seq_len = seq_len

        self.patch_num = math.ceil((seq_len - patch_len) / stride) + 1
        padding = patch_len + (self.patch_num - 1) * stride - seq_len
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))

        self.scorer_select = nn.Sequential(
            nn.Linear(patch_len, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, self.patch_num)
        )
        self.scorer_shuffle = nn.Sequential(
            nn.Linear(patch_len, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )

        self.value_embedding_org = nn.Linear(patch_len, d_model, bias=False)
        self.value_embedding_rec = nn.Linear(patch_len, d_model, bias=False)

        self.pos = pos
        if pos:
            self.position_embedding = PositionalEmbedding(d_model)

        self.dropout = nn.Dropout(dropout)
        # Learnable per-position-per-dim fusion weight
        self.alpha = nn.Parameter(torch.ones(self.patch_num, d_model) * alpha)

    # ------------------------------------------------------------------
    def _origin_view(self, x):
        x_origin = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        return rearrange(x_origin, 'b c n p -> (b c) n p')

    def _select(self, x_rec):
        # x_rec: [B, n_vars, seq_len-patch_len+1, patch_len]
        scores = self.scorer_select(x_rec)                         # [..., patch_num]
        indices = torch.argmax(scores, dim=-2, keepdim=True)       # [..., 1, patch_num]
        max_scores = torch.gather(scores, dim=-2, index=indices)   # [..., 1, patch_num]

        non_zero = max_scores != 0
        inv = (1.0 / max_scores[non_zero]).detach()

        x_rec_idx = indices.repeat(1, 1, self.patch_len, 1).permute(0, 1, 3, 2)
        selected = torch.gather(x_rec, index=x_rec_idx, dim=-2)   # [..., patch_num, patch_len]

        max_scores[non_zero] *= inv
        selected = max_scores.permute(0, 1, 3, 2) * selected
        return selected

    def _shuffle(self, selected):
        scores = self.scorer_shuffle(selected)                          # [..., patch_num, 1]
        idx = torch.argsort(scores, dim=-2, descending=True)           # [..., patch_num, 1]
        s_scores = torch.gather(scores, index=idx, dim=-2)

        non_zero = s_scores != 0
        inv = (1.0 / s_scores[non_zero]).detach()

        patch_idx = idx.repeat(1, 1, 1, self.patch_len)
        shuffled = torch.gather(selected, index=patch_idx, dim=-2)
        s_scores[non_zero] *= inv
        shuffled = s_scores * shuffled
        return shuffled

    def _rec_view(self, x):
        x_rec = x.unfold(dimension=-1, size=self.patch_len, step=1)   # [B, C, L-p+1, p]
        selected = self._select(x_rec)
        shuffled = self._shuffle(selected)
        return rearrange(shuffled, 'b c n p -> (b c) n p')

    # ------------------------------------------------------------------
    def forward(self, x):
        n_vars = x.shape[1]
        x = self.padding_patch_layer(x)

        rec_repr = self._rec_view(x)       # [B*n_vars, patch_num, patch_len]
        org_repr = self._origin_view(x)    # [B*n_vars, patch_num, patch_len]

        weight = torch.sigmoid(self.alpha)
        embedding = weight * self.value_embedding_org(org_repr) \
                  + (1 - weight) * self.value_embedding_rec(rec_repr)

        if self.pos:
            embedding = embedding + self.position_embedding(org_repr)

        return self.dropout(embedding), n_vars
