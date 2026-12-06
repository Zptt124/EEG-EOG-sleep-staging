# HMC-50 annotation budget and block layout pilot

The pilot tests whether increasing a night's annotation budget changes the Macro-F1 benefit of three distributed blocks over one contiguous block. It uses the five frozen full-source K1 checkpoints, eight existing replay rosters, and the archived last-layer calibration engine. It draws 40 paired layouts per night and roster. Budgets are 20, 60 and 120 epochs at 30 seconds per epoch.

## Sampling and scoring

- Draw each 60-minute parent layout first. The single-block start grid uses 10-epoch spacing. Each block in the distributed layout uses a 5-epoch grid within its third. Draw each smaller budget within its parent on the epoch grid. At 10 minutes, rotate the third that receives six instead of seven epochs.
- All six conditions in a draw use the same scoring epochs. Exclude both largest layouts and expand every exclusion by 30 epochs for the 15-minute margin. The audit selects the 15-minute primary margin when the median of per-night median retention is at least 50% and there are no empty draws. The shared zero-margin mask is also evaluated.
- To diagnose the 10-minute nesting effect, also draw each 10-minute layout directly from all legal epoch-grid starts. Compare the nested and independently drawn layout effects on one shared zero-margin mask covering all four conditions.
- Average draw scores within each night, then average the eight fixed rosters. Bootstrap participants and starting-model seeds jointly, preserving pairing across all conditions. The primary contrast is the 60-minute layout effect minus the 10-minute layout effect. Treat 1 percentage point as the practical interpretation scale. Report the 30-minute effect separately.
- This is an exploratory HMC development-set result. Nested samples characterize increasing budgets within selected regions, and the 10-minute diagnostic checks sensitivity to that sampling choice.

## Reproduction

Use the existing full-source and strong-layout local assets under the project root. Run with the project PyTorch environment. The pilot checks archived 30-minute predictions before starting full calibration.

```text
python -X utf8 audit.py PROJECT_ROOT OUTPUT_DIR/audit.json
python -X utf8 run.py pilot PROJECT_ROOT OUTPUT_DIR
python -X utf8 run.py full PROJECT_ROOT OUTPUT_DIR
python -X utf8 run.py summary PROJECT_ROOT OUTPUT_DIR
```

The output directory is local. Publish the aggregate audit and results only.
