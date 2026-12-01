# Checkpoints

The repository can use the two original training outputs:

- `ckpt_joint_rcj_dfsm.json` — joint checkpoint containing `state.w`,
  `best.alpha`, and `best.floor`.
- `ckpt_rcj.json` — RCJ checkpoint containing controller weights and the
  feature-normalization statistics `mu` and `sd`.

The original files use `.json` suffixes but are serialized with `torch.save`.
For a one-file inference checkpoint, run:

```bash
python scripts/export_checkpoint.py \
  --joint ckpt_joint_rcj_dfsm.json \
  --rcj ckpt_rcj.json \
  --out rcp_egs.pt
```

The repository should not contain the training corpora, AIR/MUSAN/FSD50K
datasets, or the AEC-Challenge blind set.
