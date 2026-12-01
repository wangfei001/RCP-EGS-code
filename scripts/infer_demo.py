#!/usr/bin/env python3
"""Run RCP-EGS on one far-end/microphone pair."""
import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.rcp_egs import RCPEGS, load_checkpoint, SR


def read_wav(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype='float32', always_2d=True)
    x = np.asarray(x[:, 0], dtype=np.float32)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--far', required=True, help='far-end/reference wav')
    p.add_argument('--mic', required=True, help='microphone wav')
    p.add_argument('--checkpoint', required=True, help='joint RCP-EGS checkpoint')
    p.add_argument('--base-checkpoint', default=None,
                   help='original RCJ checkpoint containing mu/sd')
    p.add_argument('--out', required=True, help='enhanced output wav')
    args = p.parse_args()

    far = read_wav(Path(args.far))
    mic = read_wav(Path(args.mic))
    n = min(len(far), len(mic))
    far, mic = far[:n], mic[:n]
    peak = max(float(np.max(np.abs(mic))), 1e-8)
    x = torch.from_numpy(far / peak).float()[None]
    y = torch.from_numpy(mic / peak).float()[None]

    ckpt = load_checkpoint(args.checkpoint, args.base_checkpoint)
    model = RCPEGS(ckpt['w'], ckpt['mu'], ckpt['sd'], ckpt['alpha'], ckpt['floor'])
    model.eval()
    with torch.no_grad():
        enhanced = model(x, y)[0].detach().cpu().numpy().astype(np.float32)
    enhanced = np.clip(enhanced * peak, -1.0, 1.0)
    sf.write(args.out, enhanced, SR)
    print(f'wrote {args.out}  samples={len(enhanced)}  fs={SR}')


if __name__ == '__main__':
    main()
