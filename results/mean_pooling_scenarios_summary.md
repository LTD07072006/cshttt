# Mean pooling + linear scenario evaluation

Checkpoint group: `checkpoints/gsc_v2/D16_mean_linear_*_best.pt`
Dataset: GSC v2 testing split, data seed 59185.

## Table 2 (Scenario A.2)

- Mean pooling + linear: **92.99% ± 0.35%** accuracy
- Parameters: **2,412**
- Macro-F1: **92.97%**
- Macro-recall: **92.97%**
- Difference from full Circle-D16 group: **-2.00 points**
- Paper reference: 92.06% ± 0.47%, paper delta -2.93

Individual test accuracies: 93.25%, 92.47%, 92.80%, 93.23%, 93.21%.

## Scenario B (mean checkpoint seed 59185)

- Clean: 93.25%
- Random shift +/-50/100/200 ms: 92.97% / 92.70% / 92.27%
- Time stretch 0.8x/0.9x/1.1x/1.2x: 80.98% / 90.76% / 89.37% / 78.36%

## Scenario D (mean checkpoint seed 59185)

- Clean: 93.25%
- White noise 20/10/0 dB: 89.73% / 76.75% / 36.85%

## Scenario E

The CPU deployment table now includes `Mean-pool-D16`:

- Parameters: 2,412
- End-to-end median latency: 9.73 ms/audio in the 20-repeat run
- Throughput: 102.8 audio/s
- Circular-head timing is not applicable.

## Scenario C

The mean-pooling checkpoint is rejected with an explicit compatibility message because it has no `forward_with_details()` or circular descriptors. The original full CircleMatch checkpoint was run separately for the qualitative circular-response scenario (`results/scenario_c_full.log`).

Raw outputs:
- `scenario_a1_gsc_v2.log`
- `scenario_a2_all.log`
- `scenario_b_mean.log`
- `scenario_b_full.log`
- `scenario_c_mean.log`
- `scenario_c_full.log`
- `scenario_d_mean.log`
- `scenario_d_full.log`
- `scenario_e_with_mean.log`

Scenario A.1 now also prints the MeanPool row for GSC v2; see `results/scenario_a1_gsc_v2.log`.
