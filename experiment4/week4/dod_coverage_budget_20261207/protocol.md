# DOD external follow-up for coverage annotation budgets

The HMC pilot fixes the candidates for this external follow-up. Run on the same DOD-H (25) and DOD-O (55) nights, frozen K1 checkpoints, replay rosters, feature normalization, signal-valid masks, and consensus hypnograms as the preceding DOD evaluation.

| Arm | Epochs assigned to early, middle and late thirds |
|---|---|
| 20 minutes, three blocks | (13), (14), (13) |
| 20 minutes, six blocks | (7, 6), (7, 7), (7, 6) |
| 30 minutes, three blocks | (20), (20), (20) |

Use the original five-epoch start grid per third. Enforce a signal-valid, non-overlapping interval for every slot, with the prescribed lengths in chronological order. Greedily maximize the mean nearest cosine similarity among remaining valid epochs, while maintaining feasibility of all slots. Freeze placements and audit geometry before reading consensus labels. Unscored epochs in a selected block consume budget and are omitted from adaptation loss. Use the untouched starting head if the block supplies no labels.

The primary contrast is 30m/3 minus 20m/6 on the three-arm shared unannotated set at zero margin, matching the HMC pilot's primary scoring rule. A two-sided paired 95% bootstrap upper endpoint below 1 percentage point meets the prespecified tolerance. A secondary analysis evaluates the key pair on a shared 15-minute margin mask. Also report the three-arm 15-minute mask, 20m/3 against the reference, 20m/6 against 20m/3, and zero-minute K1 on the corresponding masks. Report pooled estimates with the original 55:25 cohort weights plus cohort-specific estimates. Resample participants within cohort and resample the same five model seeds jointly across arms and cohorts. Average the eight fixed rosters before bootstrapping.

Report an expert anchor only when individual scorer labels are available. The reference for each expert must exclude that expert. Published human averages from other evaluation masks are contextual and cannot serve as an on-mask comparison. Publish only aggregate audit data and aggregate scores.
