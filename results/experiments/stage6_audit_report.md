# Stage 6.1 - Experimental Data Audit

**Audit date:** 2026-11-28

## 1. Experiment Directory Inspected

The following locations and files were inspected:

- `results/experiments/`
- `results/experiments/experiment_results.csv`
- `results/experiments/summary_by_category.csv`
- `results/experiments/baseline/`
- `results/experiments/cutoff_sweep/`
- `results/experiments/order_sweep/`
- `dataset/`
- `run_experiments.py`
- `ui/app.py`
- `tests/test_ui_experiments.py`

No `results/experiments/gui_runs/` directory or GUI-run metadata files are present in the workspace. Therefore, no latest complete GUI experiment run could be identified.

## 2. CSV Inventory

For the existing CLI experiment output:

- CSV files: 2
- `experiment_results.csv` records: 468
- `summary_by_category.csv` records: 78
- Source images: 36
- Filter configurations: 13
- Categories: 6
- PNG result images: 18

The 468-row result count is the actual CLI design result:

```text
36 images x 13 filter configurations = 468 runs
```

The GUI design count of 936 runs is not present in the workspace. Its 936-run calculation is 36 images x 13 configurations x 2 preprocessing states (OFF plus ON). Because no GUI-run CSV exists, 936 is not used as an observed record count.

## 3. Completeness

### Existing CLI Experiment

- All 36 source images are represented.
- All 36 source filenames match the CSV exactly; no source image is missing and no extra CSV image is present.
- All 6 categories contain 78 records.
- Each image has exactly 13 distinct filter-configuration records.
- No duplicated result records were found.
- No malformed CSV rows were found.
- No missing or extra columns were detected in `experiment_results.csv`.
- No NaN, infinite, or invalid metric values were found.
- The 18 PNG comparison images were all readable and passed Pillow verification.
- Six category PNGs are present in each of `baseline`, `cutoff_sweep`, and `order_sweep`.

The 13 configurations consist of:

- 1 Gaussian baseline at R=60
- 1 Butterworth baseline at R=60, n=2
- 4 Gaussian cutoff-sweep values: R=30, 60, 90, 120
- 4 Butterworth cutoff-sweep values: R=30, 60, 90, 120, n=2
- 3 Butterworth order-sweep values: R=60, n=1, 2, 4

All 13 configuration records occur 36 times, once per source image.

### GUI Experiment

The following cannot be verified because there is no GUI-run output:

- Latest complete GUI run
- All 936 GUI rows, if that exact design was used
- OFF and ON preprocessing state coverage
- MANUAL and AUTOMATIC preprocessing coverage
- GUI-run metadata
- GUI-run parameter and preprocessing-method records
- GUI-run result PNG availability

## 4. Parameter Consistency

### R and D0

- Gaussian `D0` values are internally consistent with the half-gain radius formula `D0 = R / sqrt(2 * ln(2))`.
- Gaussian rows: 180 valid records.
- Butterworth `actual_D0` is exactly equal to R.
- Butterworth rows: 288 valid records.
- No Gaussian or Butterworth D0 conversion inconsistency was found.

### Butterworth Order

- Butterworth order values are present as n=1, 2, 4.
- Gaussian rows have no Butterworth order as expected.
- n=2 is used for baseline and cutoff-sweep configurations.

### Preprocessing

- The existing CLI CSV schema contains no preprocessing columns.
- The existing CLI run is therefore OFF-only at the CLI level.
- No OFF/ON, MANUAL, or AUTOMATIC GUI state records are available.
- It is not possible to verify identical filter settings across GUI OFF/ON runs or per-image GUI preprocessing selections.

### Matched Half-Gain Radius

Gaussian and Butterworth use the intended matched R values:

- R=30
- R=60
- R=90
- R=120

For matched R, Gaussian D0 uses the square-root conversion while Butterworth D0 is equal to R. No inconsistency was found in the existing CLI output.

## 5. Invalid Values and Range Checks

No invalid numeric values or out-of-range metric values were found in the existing CLI CSV. Checks included:

- Finite values for processing time and response metrics
- Finite D0 and R values
- Non-negative processing time
- Otsu threshold in the range 0 to 255
- Edge density in the range 0% to 100%
- Positive D0 and R values

No duplicated CSV keys, malformed records, or invalid parameter combinations were found.

## 6. PNG Availability

All 18 PNG files under `results/experiments/baseline/`, `cutoff_sweep/`, and `order_sweep/` were readable. No missing or unreadable result PNG was found for the existing CLI experiment.

No GUI-result PNG folders are available to inspect.

## 7. Suitability for Scientific Analysis

**Existing CLI dataset:** Suitable for scientific analysis of the 468-run, non-preprocessing baseline experiment, subject to normal statistical limitations and the absence of repeated runs or uncertainty estimates.

**GUI OFF/ON, MANUAL, and AUTOMATIC dataset:** Not available and therefore not suitable for scientific analysis. It is not possible to analyze GUI preprocessing effects or compare them across ON/OFF states without the corresponding GUI-run CSV and PNG outputs.

The existing `summary_by_category.csv` is complete for the 468 CLI records, but it is an aggregate and should not replace `experiment_results.csv` for row-level checks.

## 8. Limitations and Issues

- `results/experiments/gui_runs/` does not exist.
- No GUI experiment metadata or configuration file was found.
- No GUI ON-state or OFF/ON paired rows are available.
- The existing CLI experiment does not include preprocessing-mode fields and should not be described as a GUI OFF/ON or MANUAL/AUTOMATIC experiment.
- The GUI output was not rerun and no existing result was modified.
- The audit report itself is the only file created.

## 9. Stage 6.2 Readiness

Stage 6.2 can begin for the **existing 468-run CLI scientific dataset**.

Stage 6.2 should not begin a GUI preprocessing analysis until valid GUI experiment data is available. Specifically, no claim should be made that OFF/ON, MANUAL, or AUTOMATIC GUI results have been completed or analyzed based on the current workspace contents.
