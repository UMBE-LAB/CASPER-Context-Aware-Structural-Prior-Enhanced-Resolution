# Limitations and unfinished work

Last reviewed: 2026-11-08.

## Limitations

- Trained on one domain (Montréal–Ottawa, 1 km) and eight months. The model emulates WRF, not the atmosphere,
  so it inherits WRF's biases.
- Deterministic, one hour at a time. There is no ensemble, no uncertainty estimate and no temporal consistency constraint.
- Skill degrades as the target climate moves away from the training climate; that is the paper's main finding.
  A model trained on too narrow a range can fail far outside it (for example a summer-only model applied to January).
- Applying the model to a new region needs that region's normalization handling and, for good accuracy, a small
  sample of that region's own WRF simulation.
- Toronto: only 69 contiguous hours were simulated, and no correct `geo_em` file exists, so there are no
  latitude and longitude axes and no station validation.
- Linux only, tested on one GPU model. The full model needs about 32 GB of GPU memory.
- Station comparisons mix point observations with 1 km cell means, and include WRF's own near-surface bias.

## Unfinished work

Experiments for the *npj Natural Hazards* revision are in progress and their code is not yet in this repository:

- residual-formulation runs, per-configuration normalization and additional random seeds;
- a retrained CorrDiff baseline.

The revision code will be added and tagged when the revised manuscript is submitted.
