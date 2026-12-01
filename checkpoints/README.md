# Checkpoints

This directory includes:

- `rcp_egs.pt` — portable inference checkpoint containing `w`, `mu`, `sd`,
  `alpha`, and `floor`.
- `ckpt_joint_rcj_dfsm.json` — original joint training checkpoint.
- `ckpt_rcj.json` — original RCJ checkpoint with feature-normalization
  statistics.

The original files use a `.json` suffix but are serialized with `torch.save`.
For a fresh export, run:

```bash
python scripts/export_checkpoint.py \
  --joint ckpt_joint_rcj_dfsm.json \
  --rcj ckpt_rcj.json \
  --out rcp_egs.pt
```

The repository should not contain the training corpora, AIR/MUSAN/FSD50K
datasets, or the AEC-Challenge blind set.
