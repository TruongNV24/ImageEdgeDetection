# Stage 6.5.1 - GUI Preprocessing Experiment Audit

**Audit date:** 2026-11-28

## 1. Scope

This report inspects the existing implementation only. It does not run experiments, modify code, or create result data.

Relevant implementation and documentation inspected:

- `ui/app.py`
- `ui/processing.py`
- `ui/exports.py`
- `run_experiments.py`
- `algorithms/preprocessing.py`
- `tests/test_ui_experiments.py`
- `tests/test_ui_processing.py`
- `tests/test_experiment_runner.py`
- `tests/test_ui_exports.py`
- the preprocessing and GUI experiment sections of `README.md`

The implementation supports a complete OFF, MANUAL, and AUTOMATIC workflow at the code level. No GUI run output or `results/experiments/gui_runs/` directory existed when the Stage 6.1 audit was performed.

## 2. Preprocessing Modes

### OFF

OFF performs only mandatory preparation:

- reads the source image;
- converts it to grayscale;
- resizes it with padding to 512×512;
- does not apply any optional preprocessing method.

In the runner, OFF is represented by `PreprocessingConfig(enabled=False, method="none")`, mode `"off"`, and no preprocessing parameters.

### MANUAL

MANUAL accepts one explicitly selected method and one complete parameter set. The GUI method choices are:

- Median Blur
- Gaussian Blur (spatial)
- Bilateral Filter
- Brightness + Contrast
- Gamma Correction
- CLAHE
- None

The GUI rejects the MANUAL dataset run if no enabled method other than None is selected.

Supported normalized parameters:

| Method | Parameters |
|---|---|
| Median | `kernel_size=3` |
| Gaussian spatial | `kernel_size=5`, `sigma=0.0` |
| Bilateral | `diameter=9`, `sigma_color=75.0`, `sigma_space=75.0` |
| Brightness/contrast | `brightness=0.0`, `contrast=1.0` |
| Gamma | `gamma=1.0` |
| CLAHE | `clip_limit=2.0`, `tile_grid_size=8` |

The manual GUI controls provide defaults and validate the selected values. Manual dataset experiments use the exact selected `PreprocessingConfig` for all 36 images and all 13 filter configurations.

### AUTOMATIC

AUTOMATIC analyzes the mandatory 512×512 source grayscale image with:

- mean brightness;
- contrast standard deviation;
- Laplacian-MAD noise estimate;
- isolated salt-and-pepper percentage;
- gradient edge-density percentage.

The heuristic precedence is:

1. salt-and-pepper noise → Median, 3×3;
2. general noise plus edge-rich content → Bilateral;
3. general noise without strong edge content → Spatial Gaussian;
4. underexposure → Gamma 0.7;
5. overexposure → Brightness -20, Contrast 1.0;
6. low contrast → CLAHE;
7. no significant condition → None.

If multiple conditions are detected, only one method is applied according to that precedence. The detection conditions and deferred issues are retained in CSV metadata.

Automatic mode is per-image: each source image can receive a different recommendation.

## 3. Filter and Processing Matrix

The existing `build_experiment_plan()` contains 13 configurations:

| Experiment | Algorithm | R | D0 | n |
|---|---|---:|---:|---:|
| Baseline | Gaussian | 60 | 50.959308 | — |
| Baseline | Butterworth | 60 | 60 | 2 |
| Cutoff sweep | Gaussian | 30 | 25.479654 | — |
| Cutoff sweep | Gaussian | 60 | 50.959308 | — |
| Cutoff sweep | Gaussian | 90 | 76.438962 | — |
| Cutoff sweep | Gaussian | 120 | 101.918616 | — |
| Cutoff sweep | Butterworth | 30 | 30 | 2 |
| Cutoff sweep | Butterworth | 60 | 60 | 2 |
| Cutoff sweep | Butterworth | 90 | 90 | 2 |
| Cutoff sweep | Butterworth | 120 | 120 | 2 |
| Order sweep | Butterworth | 60 | 60 | 1 |
| Order sweep | Butterworth | 60 | 60 | 2 |
| Order sweep | Butterworth | 60 | 60 | 4 |

The runner normalizes, resizes/pads, converts to grayscale, runs the filter, computes the signed raw response, postprocesses it with absolute-value min-max normalization, and applies Otsu thresholding. All input and filter parameters are shared within a mode run.

## 4. Actual Experiment Counts

One state produces:

```text
36 source images × 13 filter configurations = 468 records
```

Supported runner executions are:

| GUI/Runner selection | State rows | Paired baseline included | Record count |
|---|---|---|---:|
| OFF only | OFF | — | 468 |
| MANUAL | OFF + one manual configuration | Yes | 936 |
| AUTOMATIC | OFF + per-image automatic selection | Yes | 936 |

For a three-mode comparison:

```text
36 × 13 × 3 = 1,404 unique mode/configuration/image records
```

This means one OFF record, one MANUAL record, and one AUTOMATIC record for each source image/filter configuration.

The existing implementation does not produce all three states in a single GUI dataset run. A reproducible three-mode study requires one OFF-only run, one MANUAL run, and one AUTOMATIC run, followed by combining/deduplicating the OFF rows.

If both 936-record MANUAL and AUTOMATIC runs are executed, the combined raw output contains 1,872 rows:

- 936 MANUAL-run rows;
- 936 AUTOMATIC-run rows;
- 468 OFF baseline rows repeated once in each run.

Deduplicating by source filename, mode, filter, R, D0, n, and manual/automatic applied parameters leaves 1,404 unique three-mode records.

These counts are based on the implementation. They are not the same as the existing CLI 468-row CSV.

## 5. Pairing and Metadata

The same source filename and filter plan are used across states in each runner call. Pairing is structurally supported because each row includes:

- source filename;
- category;
- preprocessing mode;
- preprocessing enabled flag;
- applied method;
- applied parameters;
- heuristic recommended method;
- heuristic recommendation explanation;
- detected conditions;
- analysis metrics;
- algorithm;
- R;
- actual D0;
- Butterworth n;
- processing time;
- raw response min/max;
- mean absolute raw response;
- raw response standard deviation;
- Otsu threshold;
- edge density.

The dataset runner CSV has 26 fields in `METRIC_FIELDS` and is written to `experiment_results.csv`. The summary CSV is written to `summary_by_category.csv`.

The per-image processing export has a separate CSV schema with 22 fields. It includes `input_image_filename`, preprocessing metadata, algorithm, R, D0, n, processing metrics, and Otsu threshold. It does not include category.

In a runner row:

- OFF records `preprocessing_mode=off`, `preprocessing_enabled=False`, `preprocessing_method=none`, and `"{}"` parameters.
- MANUAL records `preprocessing_mode=manual`, `preprocessing_enabled=True`, and the selected normalized method/parameters.
- AUTOMATIC records `preprocessing_mode=automatic` and the per-image applied method/parameters.
- Automatic analysis and recommendation fields are present for every state because `select_preprocessing()` always analyzes and recommends, even when the mode is OFF or MANUAL.

The runner records the source filename, but not the original absolute path or original image dimensions. The source category is also present. This is sufficient to pair images by filename within the known dataset, but not for an external image archive.

## 6. Output Directory and Naming

The GUI uses:

```text
results/experiments/gui_runs/run_YYYYMMDD_HHMMSS[_suffix]
```

The function reserves a unique directory:

1. appends a timestamp;
2. checks whether the directory exists;
3. appends `_1`, `_2`, and so on if needed;
4. creates the directory with `mkdir(parents=True, exist_ok=False)`.

This avoids overwriting existing GUI experiment directories. The runner also writes:

```text
<run directory>/experiment_results.csv
<run directory>/summary_by_category.csv
```

Detailed preprocessing folders are:

- OFF: `without_preprocessing/`
- MANUAL: `with_preprocessing/<method>_<parameters>/`
- AUTOMATIC: `automatic/<method>_<parameters>/`
- AUTOMATIC with no applied operation: `automatic/none/`

Inside these folders, category comparison sheets are written under:

```text
baseline/
cutoff_sweep/
order_sweep/
```

For a two-state MANUAL run, each category should have 18 PNG sheets: 9 OFF sheets and 9 MANUAL sheets. For an AUTOMATIC run, the same two-state structure applies, with per-image recommendations reflected in the applied state.

No dataset runner is designed to export 936 or 1,404 individual preprocessed/filter PNG images. It exports representative category comparison sheets, not every image/filter result.

The separate interactive PNG export saves 12 PNG files for a two-algorithm, OFF/ON comparison and prevents implicit overwrite. Manual exports use `with_preprocessing/`; automatic exports use `automatic/`.

## 7. GUI Execution Procedure

### OFF experiment

1. Open the GUI and wait for dataset discovery to show all 36 images.
2. Select `OFF` in OPTIONAL PREPROCESSING.
3. Select `Run Dataset Experiments`.
4. Confirm the 468-run prompt.
5. Keep the generated `gui_runs/run_...` directory and its CSV/summary/PNG outputs.

The CLI command `python run_experiments.py` also performs 468 OFF-only CLI runs, but it writes to the existing CLI output location and must not be used to replace or infer GUI-run data.

### MANUAL experiment

1. Select `MANUAL`.
2. Choose exactly one preprocessing method.
3. Configure parameters explicitly and record the chosen method/parameters.
4. Keep parameters unchanged for all 36 images.
5. Confirm the GUI run prompt.
6. The run produces 936 rows: 468 OFF plus 468 rows using the fixed manual method.

A valid manual configuration must not use None. The GUI rejects None as no eligible MANUAL method.

### AUTOMATIC experiment

1. Select `AUTOMATIC`.
2. Do not set a manual method or parameters.
3. Confirm the GUI run prompt.
4. The run produces 936 rows: 468 OFF plus 468 per-image automatic selections.

AUTOMATIC is not a single fixed preprocessing method. Each image may receive median, spatial Gaussian, bilateral, gamma, brightness/contrast, CLAHE, or no optional operation.

### Reproducible three-mode dataset

For a 1,404-row unique three-mode study:

1. Run OFF and preserve the 468-row output.
2. Run one fixed MANUAL configuration and preserve 936 rows.
3. Run AUTOMATIC and preserve 936 rows.
4. Pair rows by filename/category/configuration.
5. Use OFF rows as baseline, avoiding manual or automatic duplication.
6. Verify that OFF, MANUAL, and AUTOMATIC filters use identical R/D0/n values for each filename and configuration.
7. Record the manual method and parameters in the experiment log outside the dataset CSV.

The implementation currently has no runner option that combines OFF, user-selected MANUAL, and per-image AUTOMATIC in one explicit state list.

## 8. Existing Problems and Risks

### Verified as working

- All three GUI modes exist.
- OFF is included as a baseline in MANUAL and AUTOMATIC dataset runs.
- The 13-filter plan is unchanged and shared.
- The runner validates the actual row count before writing.
- Source dataset completeness is enforced by the GUI before starting.
- GUI output directories are timestamped and collision-safe.
- Existing outputs are not overwritten by GUI runner reservation.
- CSV metadata includes applied mode, enabled state, method, parameters, recommendation, detected conditions, and metrics.
- OFF and ON processing use the same filter plan.
- Gaussian D0 is converted from R; Butterworth D0 equals R.

### Constraints and possible issues

1. **No native combined three-state run**

The GUI has one selected mode. MANUAL and AUTOMATIC each generate OFF plus ON. A combined 1,404-record run requires separate executions or a future explicit state-list API.

2. **Automatic recommendation can be None**

If no heuristic condition is detected, AUTOMATIC records mode `automatic`, enabled=False, and method `none`. It is still an OFF result semantically, but it should not be confused with the explicit OFF state in analysis.

3. **Interactive OFF/ON comparison rejects automatic no-method recommendations**

`compare_preprocessing()` raises an error if AUTOMATIC produces no enabled applied configuration. Dataset experiments handle the same case as an automatic state with no preprocessing, but interactive OFF/ON comparison may fail. This does not prevent dataset execution, but it limits complete interactive coverage.

4. **Manual method consistency**

MANUAL must use exactly one fixed configuration for all images in one run. If the GUI method or parameters are changed between reruns, the result is a different experiment and must be documented separately.

5. **OFF baseline duplication**

Running MANUAL and AUTOMATIC separately creates duplicate OFF rows. Duplicate OFF rows are not intrinsically malformed, but they must be removed or tagged if one 1,404-row paired study is required.

6. **No run-level manifest**

The CSV includes row-level metadata but does not provide a dedicated run identifier or run creation timestamp. Two GUI runs can be distinguished only by their output directory or external logging.

7. **No source path or dimensions**

The runner CSV identifies images by filename and category. It does not store absolute source path or original dimensions.

8. **No individual dataset-run PNG export**

The runner writes category comparison sheets, not a separate PNG for every image/filter/preprocessing state. Individual preprocessing PNG export is available only for interactive processing/export.

9. **Export schemas differ**

Dataset runner CSV and interactive export CSV use different field names and schemas. Combining them requires explicit renaming and validation.

10. **Potential PNG naming collisions**

Automatic result folders are keyed by method and parameter slug. Repeated parameter values remain stable, while different automatic methods can create separate folders. Existing interactive exports refuse collisions unless overwrite is explicitly enabled. Dataset runner directories are unique and use fixed category filenames.

11. **Timing is not isolated from optional preprocessing**

Dataset processing time begins immediately before the filter call and postprocessing and excludes optional preprocessing, according to `run_image_experiments()`. It does not provide repeated-run timing uncertainty.

## 9. Minimal Recommended Fixes

No algorithm or GUI behavior change is required to begin a reproducible staged experiment.

Before Stage 6.5.2, the smallest implementation changes would be:

- add an explicit runner state list that supports OFF, one MANUAL configuration, and AUTOMATIC in one run;
- add a run identifier and run timestamp to runner CSV metadata;
- include source path/dimension metadata if external reuse or provenance requires it;
- optionally add interactive export support for AUTOMATIC recommendations that return no method;
- document whether automatic `"none"` should be represented as a distinct state or treated as OFF.

These are workflow/reporting improvements, not algorithm changes.

## 10. Reproducibility Checklist

Before starting data collection:

- confirm all 36 source images are present in six categories;
- choose and record one fixed MANUAL method and all parameters;
- create and preserve one OFF run;
- create and preserve one MANUAL run;
- create and preserve one AUTOMATIC run;
- preserve each timestamped GUI directory;
- verify 468, 936, and 936 raw row counts for the three runs;
- deduplicate shared OFF rows when constructing a 1,404-row mode comparison;
- verify paired filename/configuration keys across states;
- verify Gaussian D0 and Butterworth D0/n values;
- verify no malformed, duplicate, NaN, or infinite records;
- verify expected PNG sheets and `experiment_results.csv`/`summary_by_category.csv` files.

## 11. Readiness for Stage 6.5.2

The existing implementation is ready for a Stage 6.5.2 preprocessing experiment, provided the experiment is planned in advance and OFF/MANUAL/AUTOMATIC runs are separated or combined with explicit deduplication.

No missing GUI feature prevents execution:

- OFF is supported;
- one fixed MANUAL configuration is supported;
- AUTOMATIC per-image recommendations are supported;
- OFF baselines are included in paired ON runs;
- paired filter settings are generated from the same 13-config plan;
- unique output directories prevent accidental overwrites.

The existing implementation cannot produce a 1,404-row combined file in one GUI invocation. This is a workflow limitation, not an algorithm or dataset blocker.

**Verdict:** Stage 6.5.2 can begin as a multi-run preprocessing experiment using the existing implementation. Any implementation change can wait until after the controlled runs have been executed and documented.
