# DOD external follow-up for coverage annotation budgets

K1 replay on 55 DOD-O and 25 DOD-H recordings. Cohorts are weighted 55:25. A paired percentile bootstrap resamples people within cohort and five seeds jointly.

The primary estimand is 30 minutes with three blocks minus 20 minutes with six blocks on a common unannotated scoring set. Positive differences favor the 30-minute reference. The 20-minute alternative meets the prespecified noninferiority rule if the upper endpoint of its paired 95% interval is below +1 pp.

| Comparison | DOD-O | DOD-H | Combined |
|---|---:|---:|---:|
| Reference minus 20m/6, common Δ=0 (primary) | +0.679 [-0.139, +1.486] | +0.347 [-0.249, +0.927] | +0.575 [-0.017, +1.151] |
| Reference minus 20m/6, pair Δ=15 | +1.102 [+0.203, +2.012] | +0.517 [-0.300, +1.393] | +0.919 [+0.258, +1.588] |
| Reference minus 20m/6, three-arm Δ=15 | +1.181 [+0.273, +2.096] | +0.508 [-0.358, +1.436] | +0.971 [+0.291, +1.655] |
| Reference minus 20m/3, common Δ=0 | +1.351 [+0.696, +1.986] | +1.029 [+0.432, +1.717] | +1.250 [+0.764, +1.740] |
| 20m/6 minus 20m/3, common Δ=0 | +0.672 [-0.158, +1.524] | +0.682 [-0.146, +1.616] | +0.675 [+0.047, +1.328] |

All differences are Macro-F1 percentage points with 95% intervals.

## Primary-mask Macro-F1 and anchor

| Arm | DOD-O | DOD-H | Combined |
|---|---:|---:|---:|
| zero | 53.57 | 61.63 | 56.09 |
| 20m_3 | 63.16 | 67.12 | 64.40 |
| 20m_6 | 63.83 | 67.80 | 65.07 |
| 30m_3 | 64.51 | 68.15 | 65.65 |

## Scoring retention

| Scope | DOD-O median | DOD-H median | Empty masks |
|---|---:|---:|---:|
| common0 | 88.6% | 88.6% | 0 |
| common15 | 47.8% | 48.2% | 0 |
| pair15 | 52.3% | 52.9% | 0 |

The local DOD archives provide consensus labels. An on-mask leave-one-rater-out expert comparison requires individual hypnograms.

Maximum score difference on archived 30-minute and zero-minute replay checks was 0.000000 pp.

Run `run_followup.py audit` and then `run_followup.py run` from the project root using the existing CUDA Python environment and UTF-8 mode. Run `render.py OUTPUT_DIRECTORY` to regenerate this report. See [the protocol](protocol.md) for the locked design.
