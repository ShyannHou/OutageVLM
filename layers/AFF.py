import torch
import torch.nn as nn


class AdaptiveFrequencyFusion(nn.Module):
    """
    Adaptive Frequency Fusion (AFF) module.

    Decomposes two prediction tensors (RAL branch and VLM branch) into
    low / mid / high frequency bands via FFT, then learns a per-band
    scalar weight for each source and fuses them back to time domain.

    Args:
        low_freq_ratio:  fraction of spectrum treated as low-frequency
        high_freq_ratio: fraction of spectrum treated as high-frequency
                         (counted from the *top* of the spectrum)

    Input:
        ts_pred:      [B, n_vars, pred_len]  — RAL (memory-head) prediction
        vlm_pred:     [B, n_vars, pred_len]  — VLM (multimodal-head) prediction
    Output:
        fused:        [B, n_vars, pred_len]
    """

    def __init__(self, low_freq_ratio: float = 0.1, high_freq_ratio: float = 0.3):
        super().__init__()
        self.low_freq_ratio = low_freq_ratio
        self.high_freq_ratio = high_freq_ratio

        # 6 learnable scalars: [ts_low, ts_mid, ts_high, vlm_low, vlm_mid, vlm_high]
        self.decomp_w = nn.Parameter(torch.ones(6))

    # ------------------------------------------------------------------
    def _decompose(self, signal, low_ratio, high_ratio):
        """
        FFT → split into low / high / mid bands → iFFT.
        signal: [B, n_vars, L]
        """
        fft = torch.fft.rfft(signal, dim=-1)
        freq_len = fft.shape[-1]
        seq_len = signal.shape[-1]

        low_cut = max(1, int(freq_len * low_ratio))
        high_cut = min(freq_len - 1, int(freq_len * (1 - high_ratio)))
        if low_cut >= high_cut:
            high_cut = min(freq_len, low_cut + 1)

        low_mask  = torch.zeros_like(fft)
        high_mask = torch.zeros_like(fft)
        mid_mask  = torch.zeros_like(fft)
        low_mask[...,  :low_cut]          = 1
        high_mask[..., high_cut:]         = 1
        mid_mask[...,  low_cut:high_cut]  = 1

        low  = torch.fft.irfft(fft * low_mask,  n=seq_len, dim=-1)
        high = torch.fft.irfft(fft * high_mask, n=seq_len, dim=-1)
        mid  = torch.fft.irfft(fft * mid_mask,  n=seq_len, dim=-1)
        return low, mid, high

    def forward(self, ts_pred: torch.Tensor, vlm_pred: torch.Tensor) -> torch.Tensor:
        seq_len = ts_pred.shape[-1]
        freq_len = seq_len // 2 + 1

        # Adaptive ratio for very short sequences
        if freq_len < 10:
            low_r  = min(0.3, 2.0 / freq_len)
            high_r = min(0.3, 2.0 / freq_len)
        else:
            low_r  = self.low_freq_ratio
            high_r = self.high_freq_ratio

        ts_low,  ts_mid,  ts_high  = self._decompose(ts_pred,  low_r, high_r)
        vlm_low, vlm_mid, vlm_high = self._decompose(vlm_pred, low_r, high_r)

        # Stack: [6, B, n_vars, pred_len]
        components = torch.stack(
            [ts_low, ts_mid, ts_high, vlm_low, vlm_mid, vlm_high], dim=0
        )
        weights = self.decomp_w.view(6, 1, 1, 1)
        fused = (components * weights).sum(dim=0)
        return fused
