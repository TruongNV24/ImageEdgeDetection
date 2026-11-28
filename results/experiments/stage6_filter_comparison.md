# Stage 6.3 - Gaussian vs. Butterworth Comparative Analysis

**Analysis date:** 2026-11-28

## 1. Experimental Methodology

This analysis uses the validated 468-run CLI experiment in `results/experiments/experiment_results.csv` and the category aggregates in `results/experiments/summary_by_category.csv`. The 468 rows comprise:

- 72 baseline rows
- 288 cutoff-sweep rows
- 108 Butterworth order-sweep rows

The main numerical comparison uses the 288 cutoff-sweep rows. At each R=30, 60, 90, or 120, the averages contain 36 images: 36 Gaussian rows and 36 Butterworth n=2 rows. The matched-R comparison uses:

- Gaussian D0 = R / sqrt(2 ln 2)
- Butterworth D0 = R

R is therefore a matched half-gain radius, not an identical numerical cutoff D0.

Existing PNG sheets in `results/experiments/baseline/` and `results/experiments/cutoff_sweep/` were inspected visually. The existing Stage 6.2 report was used as cutoff-analysis context. No experiment was rerun and no CSV or PNG source file was modified.

## 2. Theoretical Filter Comparison

### Gaussian High-Pass Filter

The Gaussian filter has a smooth radial transition in the frequency domain. It is commonly associated with a gradual transition between attenuated and retained frequencies and without the sharper order-dependent transition of Butterworth filters.

At the Gaussian cutoff D0, the response is 0.5 of its full-pass amplitude. With matched R, the Gaussian cutoff is D0 = R / sqrt(2 ln 2).

### Butterworth High-Pass Filter

The Butterworth filter has a transition steepness controlled by order n. For n=2, the transition is steeper than a Gaussian transition at the same matched half-gain radius, but it remains finite rather than an ideal hard cutoff.

At D0, the Butterworth amplitude response is 0.5 for every order n. Increasing n makes the transition steeper; the measured cutoff comparison in this dataset uses n=2.

### Implications

Theoretical differences do not imply a direct difference in edge quality. A sharper transition may preserve or suppress frequency bands differently, but measured edge density is further affected by absolute response, min-max normalization, Otsu thresholding, image category, and per-image frequency content.

## 3. Overall Matched-R Measurements

### 3.1 Edge Density

| R | Gaussian edge density | Butterworth n=2 edge density | Butterworth minus Gaussian | Relative difference |
|---:|---:|---:|---:|---:|
| 30 | 12.372621% | 12.134351% | -0.238270 pp | -1.926% |
| 60 | 11.104976% | 10.966629% | -0.138346 pp | -1.246% |
| 90 | 10.642391% | 10.496786% | -0.145605 pp | -1.368% |
| 120 | 10.256693% | 10.195319% | -0.061374 pp | -0.598% |

Butterworth edge density is lower than Gaussian at all four matched-R values. The absolute difference is largest at R=30 and smallest at R=120.

### 3.2 Mean Absolute Raw Response

| R | Gaussian | Butterworth n=2 | Absolute difference, Butterworth minus Gaussian | Relative difference |
|---:|---:|---:|---:|---:|
| 30 | 9.696268 | 9.607012 | -0.089257 | -0.921% |
| 60 | 6.857787 | 6.795964 | -0.061823 | -0.902% |
| 90 | 5.208622 | 5.177787 | -0.030835 | -0.592% |
| 120 | 4.033507 | 3.990036 | -0.043471 | -1.078% |

Butterworth mean absolute response is lower than Gaussian at every matched R. The absolute differences are small relative to the Gaussian values.

### 3.3 Response Standard Deviation

| R | Gaussian | Butterworth n=2 | Absolute difference, Butterworth minus Gaussian | Relative difference |
|---:|---:|---:|---:|---:|
| 30 | 15.923436 | 15.812967 | -0.110468 | -0.694% |
| 60 | 11.612523 | 11.504066 | -0.108458 | -0.934% |
| 90 | 8.948454 | 8.859776 | -0.088678 | -0.991% |
| 120 | 6.984657 | 6.870998 | -0.113659 | -1.627% |

Butterworth response variation is lower at all four R values. This follows the same close-response pattern observed for mean absolute response.

### 3.4 Processing Time

| R | Gaussian mean | Butterworth n=2 mean | Absolute difference | Butterworth relative difference |
|---:|---:|---:|---:|---:|
| 30 | 0.034408 s | 0.039989 s | 0.005580 s | +16.218% |
| 60 | 0.033586 s | 0.040435 s | 0.006849 s | +20.391% |
| 90 | 0.033576 s | 0.040123 s | 0.006547 s | +19.500% |
| 120 | 0.034386 s | 0.040586 s | 0.006200 s | +18.030% |

Butterworth mean processing time is consistently higher by approximately 5.58–6.85 ms. Gaussian and Butterworth results are close in response magnitude but separate more clearly in measured processing time.

At baseline R=60, the corresponding measured averages are:

- Edge density: Gaussian 11.104976%, Butterworth 10.966629%
- Mean absolute response: Gaussian 6.857787, Butterworth 6.795964
- Response standard deviation: Gaussian 11.612523, Butterworth 11.504066
- Processing time: Gaussian 0.033515 s, Butterworth 0.040316 s

These baseline values agree with the cutoff-sweep R=60 averages except for the independently measured processing-time averages.

![Matched-R metric comparison](stage6_filter_comparison/matched_r_metric_comparison.png)

## 4. Category-Specific Differences

The table reports Butterworth minus Gaussian edge density in percentage points.

| Category | R=30 | R=60 | R=90 | R=120 |
|---|---:|---:|---:|---:|
| Clear edges | -0.280889 pp | -0.080172 pp | -0.082843 pp | -0.023651 pp |
| Many details | -0.471687 pp | -0.392342 pp | -0.530497 pp | -0.482877 pp |
| Noisy | -0.039800 pp | +0.258128 pp | +0.508817 pp | +1.005109 pp |
| Low contrast | -0.333468 pp | -0.238800 pp | -0.274086 pp | -0.302188 pp |
| Low light | -0.109863 pp | -0.064596 pp | -0.014559 pp | -0.102806 pp |
| Overexposed | -0.193914 pp | -0.312297 pp | -0.480461 pp | -0.461833 pp |

Negative values indicate lower Butterworth edge density than Gaussian. Positive values indicate higher Butterworth edge density.

![Category edge-density differences](stage6_filter_comparison/category_edge_density_difference.png)

### Clear Edges

Butterworth edge density is lower than Gaussian at all matched-R values, with the largest difference at R=30 (-0.280889 pp). At R=120, the difference is only -0.023651 pp.

Neither filter is supported as visually superior. The existing clear-edge sheet shows continuous major outlines from both filters, and fine differences in the detected contour pixels are not enough to declare practical superiority.

### Many Details

Many-details images show the largest negative Butterworth-minus-Gaussian differences in several cutoff settings: -0.392342 pp at R=60 and -0.530497 pp at R=90.

The existing comparison sheets show dense edge maps for both filters. The Gaussian and Butterworth outputs appear close in fine-detail coverage; the small metric differences do not establish that one preserves detail better.

### Noisy

The noisy category reverses the overall direction:

- R=30: Butterworth -0.039800 pp relative to Gaussian
- R=60: Butterworth +0.258128 pp
- R=90: Butterworth +0.508817 pp
- R=120: Butterworth +1.005109 pp

The existing noisy sheet shows dense speckle-like edge responses for both filters. The larger Butterworth edge density at R=60–120 is not evidence of better noise rejection or lower false-edge rate.

### Low Contrast

Butterworth edge density is consistently lower than Gaussian by 0.238800 to 0.333468 pp over R=30–120.

The low-contrast sheet is sparse for both filters, with no evidence in the existing visuals of a clear practical advantage for one filter. A lower edge density could indicate less noise response or missing weak edges, and these outcomes cannot be separated with the available metrics.

### Low Light

Butterworth-minus-Gaussian differences are small:

- R=30: -0.109863 pp
- R=60: -0.064596 pp
- R=90: -0.014559 pp
- R=120: -0.102806 pp

The low-light sheet shows sparse detections for both filters. Differences are minor, and neither filter can be declared superior.

### Overexposed

Butterworth edge density is lower than Gaussian at R=60–120:

- R=60: -0.312297 pp
- R=90: -0.480461 pp
- R=120: -0.461833 pp

At R=30, it is also lower by -0.193914 pp. The existing overexposed sheet shows sparse contours and substantial reduction as R increases for both filters. No visual evidence demonstrates a general advantage for one filter.

## 5. Visual Analysis

The existing category sheets were inspected for representative cutoff behavior:

- Clear edges: both filters produce similarly continuous major outlines. At larger R, retained edge maps visibly thin and lose edge pixels.
- Many details: both filters create dense edge maps with substantial overlap in spatial patterns. No consistent one-filter-only improvement is visible.
- Noisy: both filters respond broadly to high-frequency content. The sheet does not support an assumption that the Butterworth result contains fewer false edges.
- Low contrast: both filters produce sparse maps. Weak scene structure and Otsu thresholding make edge continuity difficult to judge.
- Low light: both filters emphasize a small set of bright or transition regions. The maps are visually close.
- Overexposed: both filters lose substantial contour content as R increases. No ringing or artifact pattern unique to one filter is apparent in the representative sheets.

At matched R, Gaussian and Butterworth n=2 maps may look nearly identical in the representative sheets. Any differences are mostly pixel-level edge-density or threshold effects rather than visually obvious global style differences.

Possible ringing is a theoretical concern for sharp frequency transitions, but the existing Butterworth n=2 images do not provide a controlled ringing measurement or ground-truth comparison. The project should not claim confirmed ringing artifacts from these sheets.

## 6. Processing Performance

Butterworth n=2 is slower in all matched-R averages. The absolute excess is 5.580–6.849 ms per image, and the relative excess is 16.218–20.391%.

However, these are not statistical timing benchmarks:

- The experiment provides one measured processing-time value per image/run.
- There are no repeated timing trials or confidence intervals.
- The measured differences do not establish statistical significance.
- Runtime can vary with system load and implementation details.

The measured difference is consistent across R values, but the practical performance impact is small for a single 512×512 run. Gaussian is the faster filter in the measured data.

## 7. Practical Suitability

No filter is universally superior from these measurements.

- Clear edges: either filter is plausible; Gaussian and Butterworth differences are small, especially at R=120.
- Many details: neither filter demonstrates a clear quality advantage. Gaussian has slightly higher edge density across all R values in this category.
- Noisy: Butterworth edge density becomes higher than Gaussian from R=60–120, but this should not be interpreted as better noise resistance.
- Low contrast: both produce sparse edge maps; measured differences are small, and Gaussian has slightly higher edge density.
- Low light: both behave closely. Butterworth and Gaussian differences are below 0.11 percentage points at all matched R values.
- Overexposed: both lose edge density substantially with R; Gaussian is slightly higher at R=60–120.

Filter choice should depend on application priorities such as transition smoothness, computational cost, acceptable ringing, and task-specific ground-truth edge accuracy.

## 8. Limitations

- Edge density is not a measure of edge correctness or perceptual quality.
- Mean absolute response and standard deviation do not measure edge localization.
- No ground-truth edge masks or expert visual-quality labels are available.
- No repeated-run uncertainty estimates support statistical significance testing.
- Processing time is not a controlled benchmark.
- The representative PNG sheets cover category-level comparison contact sheets, not all 36 individual source images.
- Butterworth analysis is limited to n=2 in the cutoff comparison.
- The order-sweep dataset is not used to generalize Butterworth behavior beyond n=1, 2, and 4.
- No GUI, preprocessing, or ON/OFF results are included.

## 9. Academic Conclusions

At matched R values, Gaussian and Butterworth n=2 show nearly identical measured response behavior across R=30–120:

- Butterworth edge density is lower than Gaussian by 0.061–0.238 percentage points.
- Butterworth mean absolute response is lower by 0.031–0.089 response units.
- Butterworth standard deviation is lower by 0.089–0.114.
- Butterworth is slower by 5.580–6.849 ms per run.

Theoretical differences are clearer than measured differences: Gaussian uses a smooth frequency transition, while Butterworth n=2 uses a steeper transition and maintains 0.5 amplitude at D0. The numerical cutoff parameters differ because matched R is the matched half-gain radius.

Across categories, edge-density differences remain small except for many-details and noisy images at selected R values. The noisy category is the only category in which Butterworth edge density exceeds Gaussian at R=60–120. This does not establish better noise handling.

The report is suitable for inclusion in an academic project report as an empirical filter comparison if it is presented with the measured-data and limitation statements above. It should not claim one filter is universally superior or that the observed timing differences are statistically significant.
