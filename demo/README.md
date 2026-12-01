# Demo audio

Three 12-s test cases are included, one per path mode:

| Case | Path | SNR | SER |
|---|---|---:|---:|
| `00_fixed` | fixed | 5 dB | 0 dB |
| `01_abrupt` | abrupt | 0 dB | -5 dB |
| `02_gradual` | gradual | 10 dB | 5 dB |

Each case contains:

- `*_far.wav`: far-end reference
- `*_mic.wav`: microphone mixture
- `*_near.wav`: clean near-end reference
- `*_enhanced.wav`: RCP-EGS output
- `manifest.json`: case metadata

These files are evaluation examples and do not contain the training corpus.
They can be regenerated with:

```bash
python scripts/make_demo_from_pickle.py \
  --data /path/to/final_data_air_en.pkl \
  --checkpoint checkpoints/rcp_egs.pt \
  --out-dir demo \
  --count 3
```
