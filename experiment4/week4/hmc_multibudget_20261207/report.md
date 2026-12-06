# HMC-50 annotation budget and block layout

Exploratory paired analysis of random sampling on HMC-50 with the full-source K1 model.
Each result averages 50 participants, five starting-model seeds and eight fixed replay rosters.
Intervals are paired 95% bootstrap intervals. Differences are Macro-F1 percentage points.

| Shared mask | Median retention across nights | Empty draws |
|---|---:|---:|
| Δ=15 | 54.0% | 0/16000 |
| Δ=0 | 73.5% | 0/16000 |
| 10-minute sampling check, Δ=0 | 90.9% | 0/16000 |

## Primary shared scoring mask, Δ=15

| Budget | Random single block | Random block per third | Layout gain [95% CI] |
|---|---:|---:|---:|
| 10 min | 57.16 | 58.98 | +1.82 [+1.36, +2.32] |
| 30 min | 59.78 | 61.11 | +1.33 [+0.96, +1.73] |
| 60 min | 61.93 | 62.89 | +0.96 [+0.61, +1.34] |

60-minute layout gain minus 10-minute layout gain is **-0.86 [-1.27, -0.47] pp**.

## Shared scoring mask, Δ=0

| Budget | Random single block | Random block per third | Layout gain [95% CI] |
|---|---:|---:|---:|
| 10 min | 58.36 | 60.34 | +1.97 [+1.48, +2.53] |
| 30 min | 61.06 | 62.61 | +1.55 [+1.15, +1.99] |
| 60 min | 63.34 | 64.56 | +1.22 [+0.86, +1.62] |

60-minute layout gain minus 10-minute layout gain is **-0.75 [-1.19, -0.34] pp**.

The endpoint interaction interval excludes zero. Interpret its width alongside the ±1 pp practical bounds.

## Ten-minute sampling check

With a four-condition shared zero-margin mask, the nested layout effect is +2.10 [+1.61, +2.66] pp. The independently sampled layout effect is +1.99 [+1.55, +2.48] pp. Independent minus nested is **-0.11 [-0.29, +0.05] pp**.

The maximum archived 30-minute replay error across the runtime checks was 0.000000 pp.
