"""Portable implementation of RCP-EGS.

The implementation follows the training/evaluation code used for the paper:
- 1024-point STFT, 256-sample hop, periodic Hann window, center=True
- four complex MDF partitions (64 ms tail)
- 14-parameter RCJ controller
- two-scalar echo-estimate-guided secondary residual suppressor
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch

SR = 16000
NFFT = 1024
HOP = 256
PARTS = 4
EPS = 1e-12
QREF = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32
CDTYPE = torch.complex64
_HANN_CACHE = {}


def _hann(device: torch.device) -> torch.Tensor:
    key = str(device)
    if key not in _HANN_CACHE:
        _HANN_CACHE[key] = torch.hann_window(
            NFFT, periodic=True, dtype=DTYPE, device=device
        )
    return _HANN_CACHE[key]


def stft(x: torch.Tensor) -> torch.Tensor:
    return torch.stft(
        x,
        n_fft=NFFT,
        hop_length=HOP,
        win_length=NFFT,
        window=_hann(x.device),
        center=True,
        return_complex=True,
    )


def istft(x: torch.Tensor, length: int) -> torch.Tensor:
    return torch.istft(
        x,
        n_fft=NFFT,
        hop_length=HOP,
        win_length=NFFT,
        window=_hann(x.device),
        center=True,
        length=length,
    )


def _as_tensor(value: Any, device: torch.device, dtype: torch.dtype = DTYPE) -> torch.Tensor:
    return torch.as_tensor(value, dtype=dtype, device=device)


def _feature_stats(mu: Any, sd: Any, device: torch.device) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    if isinstance(mu, dict):
        mu_d = {k: _as_tensor(v, device) for k, v in mu.items()}
        sd_d = {k: _as_tensor(v, device) for k, v in sd.items()}
    else:
        # Accept a flat 11-vector used by the original LGC checkpoint.
        mu_t = _as_tensor(mu, device).flatten()
        sd_t = _as_tensor(sd, device).flatten()
        if mu_t.numel() != 11 or sd_t.numel() != 11:
            raise ValueError("Expected feature statistics with 11 values or dict keys {'q','k'}.")
        mu_d = {"q": mu_t[:6], "k": mu_t[6:]}
        sd_d = {"q": sd_t[:6], "k": sd_t[6:]}
    return mu_d, sd_d


def forward_rc_pfdkf(
    x: torch.Tensor,
    y: torch.Tensor,
    w: Any,
    mu: Any,
    sd: Any,
    device: Optional[torch.device] = None,
    return_residual_spectrum: bool = False,
):
    """Run the RC-PFDKF front-end.

    Args:
        x, y: tensors shaped [B, N] or [N].
        w: 14 controller parameters.
        mu, sd: feature normalization statistics for the q and gate paths.
    Returns:
        Time-domain residual [B, N], optionally with its complex spectrum.
    """
    device = device or DEVICE
    if x.ndim == 1:
        x = x.unsqueeze(0)
    if y.ndim == 1:
        y = y.unsqueeze(0)
    x = x.to(device=device, dtype=DTYPE)
    y = y.to(device=device, dtype=DTYPE)
    w = _as_tensor(w, device)
    if w.numel() != 14:
        raise ValueError(f"RCJ expects 14 parameters, got {w.numel()}.")
    mu_d, sd_d = _feature_stats(mu, sd, device)

    X = stft(x)
    Y = stft(y)
    bsz, nfreq, nframe = X.shape
    H = [torch.zeros((bsz, nfreq), dtype=CDTYPE, device=device) for _ in range(PARTS)]
    Pcov = [torch.ones((bsz, nfreq), dtype=DTYPE, device=device) for _ in range(PARTS)]
    sig = torch.full((bsz, nfreq), 1e-6, dtype=DTYPE, device=device)
    sxe = torch.zeros((bsz, nfreq), dtype=CDTYPE, device=device)
    sxx = torch.zeros((bsz, nfreq), dtype=DTYPE, device=device)
    see = torch.zeros((bsz, nfreq), dtype=DTYPE, device=device)
    dh_prev = torch.zeros((bsz, nfreq), dtype=DTYPE, device=device)
    mz = torch.zeros((bsz, nfreq), dtype=DTYPE, device=device)
    rf = torch.full((bsz,), 1e-6, dtype=DTYPE, device=device)
    rs = torch.full((bsz,), 1e-6, dtype=DTYPE, device=device)
    residual_frames = []

    for t in range(nframe):
        xp = [X[:, :, t-p] if t >= p else torch.zeros((bsz, nfreq), dtype=CDTYPE, device=device)
              for p in range(PARTS)]
        yhat = sum(H[p] * xp[p] for p in range(PARTS))
        err = Y[:, :, t] - yhat

        sig = .97 * sig + .03 * torch.abs(err) ** 2
        S = sum(torch.abs(xp[p]) ** 2 * Pcov[p] for p in range(PARTS)) + sig + EPS
        fx = torch.mean(torch.abs(xp[0]) ** 2, dim=1)
        fy = torch.mean(torch.abs(Y[:, :, t]) ** 2, dim=1)
        fe = torch.mean(torch.abs(err) ** 2, dim=1)
        rf = .9 * rf + .1 * fe
        rs = .99 * rs + .01 * fe
        coh = (
            torch.abs(torch.sum(xp[0] * torch.conj(Y[:, :, t]), dim=1)) ** 2
            / (torch.sum(torch.abs(xp[0]) ** 2, dim=1) * torch.sum(torch.abs(Y[:, :, t]) ** 2, dim=1) + EPS)
        )
        qfeat = torch.stack(
            [torch.log(fx + EPS), torch.log(fy + EPS), torch.log(fe + EPS), coh,
             torch.log(rf + EPS), torch.log((rf + EPS) / (rs + EPS))],
            dim=1,
        )
        qraw = w[0] + ((qfeat - mu_d["q"]) / sd_d["q"]) @ w[1:7]
        qnom = torch.pow(torch.tensor(10., dtype=DTYPE, device=device), torch.clamp(qraw, -8., -1.))

        z = torch.abs(err) ** 2 / torch.clamp(S, min=EPS)
        sxe = .9 * sxe + .1 * xp[0] * torch.conj(err)
        sxx = .9 * sxx + .1 * torch.abs(xp[0]) ** 2
        see = .9 * see + .1 * torch.abs(err) ** 2
        rho = torch.abs(sxe) ** 2 / (sxx * see + EPS)
        mz = .9 * mz + .1 * torch.log(z + EPS)
        # The coefficient-change statistic is computed after the update below.
        # For the current frame it uses the previous frame's change.
        feat = torch.stack(
            [torch.log(z + EPS), torch.log(rho + EPS), torch.log(sig + EPS),
             torch.log(dh_prev + EPS), mz],
            dim=-1,
        )
        araw = w[7] + ((feat - mu_d["k"]) / sd_d["k"]) @ w[8:13]
        aclip = torch.clamp(araw, -0.7, 0.7)
        scale = torch.exp(aclip)
        beta = torch.clamp(w[13], -2., 2.)
        qadd = qnom * torch.exp(torch.clamp(beta * aclip.mean(dim=1), -2., 2.))
        qadd = torch.clamp(qadd, 1e-8, 1e-1)

        k0 = torch.stack([Pcov[p] * torch.conj(xp[p]) / torch.clamp(S, min=EPS) for p in range(PARTS)], dim=0)
        gain = k0 * scale.unsqueeze(0)
        quse = qadd[:, None]
        new_h = []
        new_p = []
        dh_accum = torch.zeros((bsz, nfreq), dtype=DTYPE, device=device)
        for p in range(PARTS):
            delta = gain[p] * err
            new_h.append(H[p] + delta)
            dh_accum = dh_accum + torch.abs(delta) ** 2
            att = torch.clamp(1. - torch.real(gain[p] * xp[p]), min=0.)
            new_p.append(att * Pcov[p] + quse + EPS)
        H, Pcov = new_h, new_p
        dh_prev = dh_accum / PARTS
        residual_frames.append(err)

    residual_spectrum = torch.stack(residual_frames, dim=-1)
    residual = istft(residual_spectrum, x.shape[1])
    if return_residual_spectrum:
        return residual, residual_spectrum
    return residual


def apply_egsres(
    residual: torch.Tensor,
    mic: torch.Tensor,
    alpha: float,
    floor: float,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Apply the two-scalar echo-estimate-guided secondary suppression."""
    device = device or DEVICE
    if residual.ndim == 1:
        residual = residual.unsqueeze(0)
    if mic.ndim == 1:
        mic = mic.unsqueeze(0)
    residual = residual.to(device=device, dtype=DTYPE)
    mic = mic.to(device=device, dtype=DTYPE)
    comp = mic - residual
    Rs = stft(residual)
    Es = stft(comp)
    pr = torch.abs(Rs).square()
    pe = torch.abs(Es).square()
    gain = torch.sqrt(torch.clamp(1.0 - alpha * pe / (pr + 1e-8), min=floor, max=1.0))
    enhanced = istft(gain * Rs, residual.shape[1])
    return enhanced


class RCPEGS(torch.nn.Module):
    """Inference wrapper with a single 14+2 parameter state."""

    def __init__(self, w, mu, sd, alpha, floor, device: Optional[torch.device] = None):
        super().__init__()
        self.device = device or DEVICE
        self.w = torch.nn.Parameter(_as_tensor(w, self.device), requires_grad=False)
        self.mu = mu
        self.sd = sd
        self.alpha = float(alpha)
        self.floor = float(floor)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        residual = forward_rc_pfdkf(x, y, self.w, self.mu, self.sd, device=self.device)
        enhanced = apply_egsres(residual, y, self.alpha, self.floor, device=self.device)
        return enhanced


def _load_torch_or_json(path: Union[str, Path]):
    path = Path(path)
    try:
        return torch.load(path, map_location="cpu")
    except Exception:
        return json.loads(path.read_text())


def load_checkpoint(path: Union[str, Path], base_checkpoint: Optional[Union[str, Path]] = None):
    """Load a portable or original RCP-EGS checkpoint.

    Parameters
    ----------
    path:
        Either a dictionary containing ``w``, ``mu``, ``sd``, ``alpha`` and
        ``floor``, or an original training checkpoint containing
        ``state`` and ``best``.
    base_checkpoint:
        Original RCJ checkpoint containing ``mu`` and ``sd`` when the joint
        checkpoint does not include them.
    """
    obj = _load_torch_or_json(path)
    if not isinstance(obj, dict):
        raise ValueError("Checkpoint must contain a dictionary.")

    if all(k in obj for k in ("w", "mu", "sd", "alpha", "floor")):
        return obj

    state = obj.get("state", obj)
    w = state.get("w")
    if w is None:
        best = obj.get("best", {})
        w = best.get("weights")
    if w is None:
        raise ValueError("Could not find controller weights in checkpoint.")

    mu = obj.get("mu")
    sd = obj.get("sd")
    if (mu is None or sd is None) and base_checkpoint is not None:
        base = _load_torch_or_json(base_checkpoint)
        mu = base.get("mu", base.get("state", {}).get("mu"))
        sd = base.get("sd", base.get("state", {}).get("sd"))
    if mu is None or sd is None:
        raise ValueError("Feature statistics mu/sd are required; provide --base-checkpoint.")
    best = obj.get("best", {})
    alpha = best.get("alpha", obj.get("alpha", 1.0))
    floor = best.get("floor", obj.get("floor", 0.05))
    return {"w": w, "mu": mu, "sd": sd, "alpha": alpha, "floor": floor}
