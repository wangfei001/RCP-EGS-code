#!/usr/bin/env python3
"""Jointly fine-tune the RCJ controller and the two EG-SRES scalars.

Expected dataset rows are pickle dictionaries with the following fields:
    split, far, mic, echo, near, mask, cut_sec
This mirrors the FINAL-DATA format used in the paper. The base checkpoint
must contain the RCJ weights and feature-normalization statistics.
"""
import argparse
import math
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch
from pesq import pesq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.rcp_egs import (
    RCPEGS, EPS, DTYPE, CDTYPE, DEVICE, load_checkpoint, stft, istft,
    forward_rc_pfdkf,
)


def split_rows(rows, split):
    return [r for r in rows if r.get('split') == split]


FRAME = 320
METRIC_HOP = 160


def seg_erle(row, enhanced):
    n = min(len(enhanced), len(row['echo']))
    dhat = row['mic'][:n] - enhanced[:n]
    echo = row['echo'][:n]
    mask = row['mask'][:n]
    vals = []
    for a in range(0, n - FRAME + 1, METRIC_HOP):
        b = a + FRAME
        nf = ~mask[a:b]
        if nf.sum() < FRAME // 2:
            continue
        pe = np.mean(echo[a:b][nf] ** 2)
        pe2 = np.mean((dhat[a:b][nf] - echo[a:b][nf]) ** 2)
        if pe < 1e-10:
            continue
        vals.append(10 * np.log10((pe + 1e-12) / (pe2 + 1e-12)))
    return float(np.mean(vals)) if vals else float('nan')


def pesq_score(row, enhanced):
    n = min(len(enhanced), len(row['near']))
    near = np.clip(row['near'][:n], -1, 1).astype(np.float32)
    enh = np.clip(enhanced[:n], -1, 1).astype(np.float32)
    return float(pesq(16000, near, enh, 'wb'))


def validation_metrics(model, rows, x, y):
    model.eval()
    with torch.no_grad():
        enh = model(x, y).cpu().numpy()
    er = np.asarray([seg_erle(r, e) for r, e in zip(rows, enh)])
    pq = np.asarray([pesq_score(r, e) for r, e in zip(rows, enh)])
    return float(np.nanmean(er)), float(np.nanmean(pq))


def tensor_rows(rows):
    x = torch.tensor(np.stack([r['far'] for r in rows]), dtype=DTYPE, device=DEVICE)
    y = torch.tensor(np.stack([r['mic'] for r in rows]), dtype=DTYPE, device=DEVICE)
    echo = torch.tensor(np.stack([r['echo'] for r in rows]), dtype=DTYPE, device=DEVICE)
    near = torch.tensor(np.stack([r['near'] for r in rows]), dtype=DTYPE, device=DEVICE)
    mask = torch.tensor(np.stack([r['mask'] for r in rows]), dtype=torch.bool, device=DEVICE)
    return x, y, echo, near, mask


class TrainableRCPEGS(torch.nn.Module):
    def __init__(self, w, mu, sd):
        super().__init__()
        self.w = torch.nn.Parameter(torch.as_tensor(w, dtype=DTYPE, device=DEVICE).clone())
        self.mu = mu
        self.sd = sd
        self.a_raw = torch.nn.Parameter(torch.tensor(0.0, device=DEVICE))
        self.f_raw = torch.nn.Parameter(torch.tensor(math.log(0.1 / 0.9), device=DEVICE))

    def alpha(self):
        return 2.0 * torch.sigmoid(self.a_raw)

    def floor(self):
        return 0.5 * torch.sigmoid(self.f_raw)

    def forward(self, x, y):
        residual = forward_rc_pfdkf(x, y, self.w, self.mu, self.sd, device=DEVICE)
        comp = y - residual
        rs = stft(residual)
        es = stft(comp)
        pr = torch.abs(rs).square()
        pe = torch.abs(es).square()
        gain = torch.sqrt(torch.clamp(
            1.0 - self.alpha() * pe / (pr + 1e-8),
            min=self.floor().clamp(max=1.0),
            max=1.0,
        ))
        enhanced = istft(gain * rs, residual.shape[1])
        return enhanced


def cut_weights(rows, length, device=DEVICE):
    w = torch.ones((len(rows), length), dtype=DTYPE, device=device)
    for j, row in enumerate(rows):
        for c in row.get('cut_sec', []):
            a = max(0, int(c * 16000))
            b = min(length, a + 8000)
            if b > a:
                w[j, a:b] = 2.0
    return w


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--base-checkpoint', required=True,
                   help='checkpoint with w/mu/sd, or a joint checkpoint')
    p.add_argument('--out', default='checkpoints/rcp_egs.pt')
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--seed', type=int, default=20261128)
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    ckpt = load_checkpoint(args.base_checkpoint)
    tr = split_rows(pickle.load(open(args.data, 'rb')), 'train')
    va = split_rows(pickle.load(open(args.data, 'rb')), 'val')
    model = TrainableRCPEGS(ckpt['w'], ckpt['mu'], ckpt['sd'])
    opt = torch.optim.Adam([
        {'params': [model.w], 'lr': 2e-4},
        {'params': [model.a_raw, model.f_raw], 'lr': 1e-2},
    ])
    xtr, ytr, etr, ntr, mtr = tensor_rows(tr)
    xva, yva, _, _, _ = tensor_rows(va)
    base_erle, base_pesq = validation_metrics(model, va, xva, yva)
    print(f'baseline validation ERLE={base_erle:.6f} PESQ-WB={base_pesq:.6f}')
    best_score = float('-inf')
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(tr), device=DEVICE)
        losses = []
        for a in range(0, len(tr), args.batch):
            idx = perm[a:a + args.batch]
            enh = model(xtr[idx], ytr[idx])
            m = min(enh.shape[1], etr.shape[1])
            wt = cut_weights([tr[i] for i in idx.tolist()], m)
            valid = (~mtr[idx, :m]).float()
            err = (ytr[idx, :m] - enh[:, :m]) - etr[idx, :m]
            echo_loss = (err.square() * valid * wt).sum() / (
                (etr[idx, :m].square() * valid * wt).sum() + EPS)
            near_loss = ((ntr[idx, :m] - enh[:, :m]).square() * mtr[idx, :m].float() * wt).sum() / (
                (ntr[idx, :m].square() * mtr[idx, :m].float() * wt).sum() + EPS)
            loss = 0.9 * echo_loss + 0.1 * near_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        val_erle, val_pesq = validation_metrics(model, va, xva, yva)
        score = 0.5 * (val_erle - base_erle) + 5.0 * (val_pesq - base_pesq)
        print(f'epoch={epoch} train_loss={np.mean(losses):.6f} val_erle={val_erle:.6f} '
              f'val_pesq={val_pesq:.6f} score={score:.6f} '
              f'alpha={float(model.alpha()):.6f} floor={float(model.floor()):.6f}')
        if score > best_score:
            best_score = score
            best = {
                'w': model.w.detach().cpu(),
                'mu': ckpt['mu'],
                'sd': ckpt['sd'],
                'alpha': float(model.alpha()),
                'floor': float(model.floor()),
                'val_erle': val_erle,
                'val_pesq': val_pesq,
                'score': score,
            }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best, out)
    print(f'saved {out}')


if __name__ == '__main__':
    main()
