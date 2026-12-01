# Demo audio

Each demo folder contains:

- `*_far.wav`: far-end reference
- `*_mic.wav`: microphone mixture
- `*_enhanced.wav`: RCP-EGS output
- `manifest.json`: case metadata

Generate three evaluation cases after obtaining the two checkpoints:

```bash
python scripts/make_demo_from_pickle.py \
  --data /path/to/final_data_air_en.pkl \
  --checkpoint /path/to/ckpt_joint_rcj_dfsm.json \
  --base-checkpoint /path/to/ckpt_rcj.json \
  --out-dir demo \
  --count 3
```

The demo generator selects one fixed, one abrupt and one gradual clip when
available.
