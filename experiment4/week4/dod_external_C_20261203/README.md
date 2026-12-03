# DOD-O + DOD-H external confirmation

This study transfers the four-arm fixed-budget HMC protocol at `271b871` to the official Dreem release at [Zenodo 15900394](https://doi.org/10.5281/zenodo.15900394). Use 55 DOD-O and 25 DOD-H records and fixed cohort weights 55/80 and 25/80. The DOD-O file without consensus listed by the authors is excluded. Data, prediction caches, per-record selections and other record-specific outputs are local.

## Frozen rules before external scores

- Reuse five frozen full-source K1 heads, roster IDs 01, 05, 09, 13, 17, 21, 26, 30, and the original source replay and calibration parameters. Start at the frozen checkpoint independently for each scheme.
- Use the synchronized signal duration, given the absence of a shared independently defined lights-off/on window. Candidate windows use complete consecutive 30-second epochs. An epoch must be finite and nonconstant in both derived modalities, using the original time axis. Signal-invalid comparison epochs are also excluded. Invalid neighbors in K1 context are replaced with the center epoch.
- Use F4−M1 directly in DOD-H and reconstruct F4−M1 as (F4−O2) + (O2−M1) in DOD-O. Subtract EOG2 from EOG1. Read the stored samples at their numeric scale, following the authors' [EDF converter](https://github.com/Dreem-Organization/dreem-learning-open/blob/master/convert_data_to_edf.py), which writes those numbers as µV. Some DOD HDF5 description entries say mV, in conflict with the converter and the numerical amplitude. Record the discrepancy and the adopted converter convention. At 250 Hz, resample 2/5 to 100 Hz and use the archived 30k EMA feature extractor.
- Generate and freeze selections before reading sleep-stage values. Keep the nominal budget at 60 epochs. Official unscored epochs use −1, consume selected slots without replacement, and are masked in calibration and scoring. If a selected scheme has zero usable labels, it uses zero-shot predictions. For a shorter consensus vector, use the [authors' centered padding rule](https://github.com/Dreem-Organization/dreem-learning-open/blob/master/dreem_learning_open/preprocessings/h5_to_memmap.py) when the difference is even.
- Score all legal 5-minute-grid single blocks against 40 independent paired random triples from a 2.5-minute grid, using PCG64 with SeedSequence [20261203, cohort index, record index, roster]. Coverage uses the HMC definition and only valid signal. The calibrated arms and zero-shot are scored on the same unlabelled epochs, excluding the union of all four decisions and each side's 15-minute margin. Report Δ=0 and Δ=15 averaged over classes present in the common truth as sensitivity analyses.
- Use fixed-roster means and shared model-seed bootstrap across cohorts, with separate within-cohort resampling of participants. Both predeclared 95% interval lower bounds must exceed zero for a joint confirmation of the layout and coverage gains. Report each cohort separately and report D−A and improvements relative to zero-shot.

## Run

Use the same `EEG_PROJECT` and `EEG_RUN` environment and assets as the [HMC run](../strong_layout_C_20261203). Use the archived feature model at `76779eac`, its previously verified EEGDM vendor files and 30k checkpoint, and the frozen adapter `experiment4/week4/cd_context_20261129/isruc_preflight/extract_09.py` at `7f9abcc`. Python requires h5py in addition to the HMC dependencies.

1. Download the archives from Zenodo and verify both official checksums.
2. Run `prepare.py --audit --input INPUT --work WORK` to verify channel and label-array metadata without reading label values. Review the results before scoring.
3. Run `prepare.py --input INPUT --work WORK --adapter ADAPTER --archive ARCHIVE --vendor VENDOR --checkpoint CHECKPOINT`.
4. Freeze a local JSON manifest with `hypnogram_path` set to `hypnogram`, `score_authorized` set to true, and a `files` object of local paths and SHA-256 hashes covering the reviewed metadata, extraction and scoring code, inputs and model assets.
5. Run `run.py --input INPUT --work WORK --lock LOCK`, then `report.py WORK results.json`. Publish aggregate results and the parameter lock. Retain the local manifest and record-level files locally.
