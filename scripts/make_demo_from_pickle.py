#!/usr/bin/env python3
"""Select a few evaluation clips and write far/mic/enhanced demo wavs."""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.rcp_egs import RCPEGS, load_checkpoint, SR


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, help='FINAL-DATA pickle file')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--base-checkpoint', default=None)
    p.add_argument('--out-dir', default='demo')
    p.add_argument('--split', default='test')
    p.add_argument('--count', type=int, default=3)
    args = p.parse_args()

    rows = pickle.load(open(args.data, 'rb'))
    rows = [r for r in rows if r.get('split') == args.split]
    if not rows:
        raise RuntimeError(f'No rows for split={args.split}')
    # Prefer one clip from each path mode when available.
    selected = []
    seen = set()

    def add_row(row):
        key = row.get('id')
        if key is None:
            key = (row.get('path_mode'), row.get('snr'), row.get('ser'), len(row['far']))
        if key not in seen:
            selected.append(row)
            seen.add(key)

    for mode in ['fixed', 'abrupt', 'gradual']:
        candidates = [r for r in rows if r.get('path_mode') == mode]
        if candidates:
            add_row(candidates[0])
    for row in rows:
        add_row(row)
    selected = selected[:args.count]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = load_checkpoint(args.checkpoint, args.base_checkpoint)
    model = RCPEGS(
        ckpt['w'], ckpt['mu'], ckpt['sd'], ckpt['alpha'], ckpt['floor'],
        device=torch.device('cpu'),
    )
    model.eval()
    manifest = []
    for i, row in enumerate(selected):
        name = f'{i:02d}_{row["path_mode"]}'
        far = np.asarray(row['far'], dtype=np.float32)
        mic = np.asarray(row['mic'], dtype=np.float32)
        near = np.asarray(row['near'], dtype=np.float32)
        n = min(len(far), len(mic), len(near))
        far, mic, near = far[:n], mic[:n], near[:n]
        peak = max(float(np.max(np.abs(mic))), 1e-8)
        x = torch.from_numpy(far / peak).float()[None]
        y = torch.from_numpy(mic / peak).float()[None]
        with torch.no_grad():
            enh = model(x, y)[0].detach().cpu().numpy().astype(np.float32)
        enh = np.clip(enh * peak, -1.0, 1.0)
        sf.write(out / f'{name}_far.wav', np.clip(far, -1, 1), SR, subtype='PCM_16')
        sf.write(out / f'{name}_mic.wav', np.clip(mic, -1, 1), SR, subtype='PCM_16')
        sf.write(out / f'{name}_near.wav', np.clip(near, -1, 1), SR, subtype='PCM_16')
        sf.write(out / f'{name}_enhanced.wav', enh, SR, subtype='PCM_16')
        manifest.append({
            'name': name,
            'id': row.get('id'),
            'path_mode': row.get('path_mode'),
            'snr': row.get('snr'),
            'ser': row.get('ser'),
            'rir_type': row.get('rir_type'),
            'far': f'{name}_far.wav',
            'mic': f'{name}_mic.wav',
            'near': f'{name}_near.wav',
            'enhanced': f'{name}_enhanced.wav',
            'alpha': float(ckpt['alpha']),
            'floor': float(ckpt['floor']),
        })
        print(name, row.get('snr'), row.get('ser'))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'wrote {len(manifest)} demos to {out}')


if __name__ == '__main__':
    main()
