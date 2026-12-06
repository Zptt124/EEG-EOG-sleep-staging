# HMC-50 annotation budget and block layout pilot

This exploratory paired experiment compares one randomly placed block with one randomly placed block in each night third, at annotation budgets of 10, 30 and 60 minutes. It uses the frozen full-source K1 checkpoints and a shared scoring mask.

- [Results and protocol summary](report.md)
- [Layout gain figure](layout_gain.png)
- [Mask audit](audit.json) and [aggregate results](summary.json)
- [Audit](audit.py), [calibration and bootstrap](run.py), and [report renderer](report.py)

From this directory, use the existing project Python environment and original local HMC-50 assets.

```text
python -X utf8 audit.py PROJECT_ROOT OUTPUT_DIR/audit.json
python -X utf8 run.py pilot PROJECT_ROOT OUTPUT_DIR
python -X utf8 run.py full PROJECT_ROOT OUTPUT_DIR
python -X utf8 run.py summary PROJECT_ROOT OUTPUT_DIR
python -X utf8 report.py OUTPUT_DIR
```
