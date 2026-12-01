# RCP-EGS

Reference implementation of **Reliability-Conditioned PFDKF with
Echo-Estimate-Guided Suppression (RCP-EGS)** for low-complexity acoustic echo
cancellation.

The implementation follows the code used for the paper:

- 1024-point STFT, hop 256, periodic Hann window, `center=True`
- four complex MDF partitions, 64-ms tail
- 14-parameter RCJ controller
- two-parameter EG-SRES secondary residual suppressor
- 16 trainable parameters in total

## Repository layout

```text
model/rcp_egs.py                 model and checkpoint utilities
scripts/infer_demo.py            run one far/mic pair
scripts/make_demo_from_pickle.py generate demo clips from FINAL-DATA pickle
demo/                            three 12-s demo cases and metadata
checkpoints/                     local checkpoint instructions
```

Three 12-s demo cases are included under `demo/`: fixed, abrupt, and gradual paths.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Checkpoints

A portable inference checkpoint is already included at `checkpoints/rcp_egs.pt`.
The original training outputs are also included. They can be merged again with:

```bash
python scripts/export_checkpoint.py \
  --joint checkpoints/ckpt_joint_rcj_dfsm.json \
  --rcj checkpoints/ckpt_rcj.json \
  --out checkpoints/rcp_egs.pt
```

## Quick demo

With the merged checkpoint:

```bash
python scripts/infer_demo.py \
  --far demo/00_fixed_far.wav \
  --mic demo/00_fixed_mic.wav \
  --checkpoint checkpoints/rcp_egs.pt \
  --out demo/00_fixed_enhanced.wav
```

## Training (reference implementation)

The training script expects the FINAL-DATA pickle format and an RCJ checkpoint
containing weights and feature-normalization statistics:

```bash
python scripts/train_joint.py \
  --data /path/to/final_data_air_en.pkl \
  --base-checkpoint checkpoints/ckpt_rcj.json \
  --out checkpoints/rcp_egs.pt \
  --epochs 6 \
  --batch 8
```

It uses the normalized echo/near-end objective and the same validation
ERLE/PESQ selection score as the paper.

## Reference

The method, equations and experimental protocol are described in the
accompanying manuscript under review. The implementation is intentionally
limited to the proposed RCP-EGS model and does not redistribute the training
corpora or the AEC-Challenge blind test set.
