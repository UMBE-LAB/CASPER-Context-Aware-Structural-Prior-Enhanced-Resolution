# Limitations

Last reviewed: 2026-12-14.

- Trained on one domain (Montréal–Ottawa, 1 km) and eight months. The model emulates WRF, not the atmosphere,
  so it inherits WRF's biases.
- Deterministic, one hour at a time. There is no ensemble, no uncertainty estimate and no temporal consistency constraint.
- Skill degrades as the target climate moves away from the training climate; that is the paper's main finding.
  Beyond about two units of climatological distance the model is, in most cases, no more accurate than the
  interpolated input (for example a summer-only model applied to January). Without the structural prior
  (`model.residual_skip: false`) such a model fails by more than 10 K.
- The results concern dry-bulb temperature. Relative humidity is improved near the surface and in its fine-scale
  structure only, 2 m humidity and 10 m wind are not predicted, and the output does not support humid-heat indices.
- The relative humidity at air temperature uses a pressure map of the Montréal–Ottawa domain (`humidity.py`);
  for another region the map has to be built from that region's simulation, and humidity is left out of the
  fine-tuning loss.
- Applying the model to a new region needs that region's normalization handling and, for good accuracy, a small
  sample of that region's own WRF simulation.
- Linux only, tested on one GPU model. The full model needs about 32 GB of GPU memory.
- Station comparisons mix point observations with 1 km cell means, and include WRF's own near-surface bias.
