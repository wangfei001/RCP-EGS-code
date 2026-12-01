#!/usr/bin/env python3
"""Merge an RCP-EGS joint checkpoint with the RCJ normalization checkpoint."""
import argparse
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    try:
        return torch.load(path, map_location='cpu')
    except Exception:
        import json
        return json.loads(Path(path).read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--joint', required=True)
    p.add_argument('--rcj', required=True)
    p.add_argument('--out', default='checkpoints/rcp_egs.pt')
    args = p.parse_args()
    j = load(args.joint)
    r = load(args.rcj)
    state = j.get('state', {})
    w = state.get('w', j.get('best', {}).get('weights'))
    if w is None:
        raise RuntimeError('joint checkpoint does not contain controller weights')
    if 'mu' not in r or 'sd' not in r:
        raise RuntimeError('RCJ checkpoint does not contain mu/sd')
    best = j.get('best', {})
    out = {
        'w': w,
        'mu': r['mu'],
        'sd': r['sd'],
        'alpha': float(best.get('alpha', 1.0)),
        'floor': float(best.get('floor', 0.05)),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f'saved {args.out}')
    print(f'alpha={out["alpha"]:.6f} floor={out["floor"]:.6f}')


if __name__ == '__main__':
    main()
