# Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `num_channels must be divisible by num_groups` | `base_channels × multiplier` is not a multiple of 32 at some level | Use `base_channels` of 32 or a multiple of it |
| `CUDA out of memory` at the start of training | Another process is using the card, or the card is too small | Check `nvidia-smi`. The full model needs about 32 GB |
| A training stops after a few iterations with `CUDA out of memory`, then fails again | Another user started on the same GPU | Wait for the card to be free, then resume with `--checkpoint` |
| Temperature is off by several kelvin, everywhere | Inputs or outputs use different normalization statistics from the checkpoint's | Use the `normalization_params.json` the model was trained with, or `experiments/transfer/norm_bridge.py` |
| `Data path not found: ..._preprocessed` | `data.paths.processed` is wrong, or preprocessing has not run | Check the path. It is relative to where you start the script |
| `ModuleNotFoundError: wandb` | Environment is incomplete; `train.py` imports it even when logging is off | `pip install -r requirements.txt` |
| `Could not read sample file ...` | A corrupt `.npz` file | Regenerate that sample, then resume with `--checkpoint` |
| Size mismatch on a new domain | Grid is not a multiple of the network's downsampling factor | CASPER handles this. The GAN baseline needs reflection padding |
| `No such file or directory` under `/tmp` after a reboot | Fast-disk copies of the data were in `/tmp`, which is cleared at reboot | Keep staged data somewhere persistent |
| `CUDA unknown error` on every GPU after a card fails | A driver-level fault blocks CUDA for the whole machine | Reboot |
| The quick-start reports `OUT OF TOLERANCE` | Different package versions or a code change | Compare `pip list` with `requirements.txt`. If the difference is intended, see [validation.md](validation.md) |
| `pytest` tries to use a GPU | It should not: `tests/conftest.py` hides GPUs | Run from the repository root |

If you meet a new problem, please open an issue, and add it here when it is solved.
