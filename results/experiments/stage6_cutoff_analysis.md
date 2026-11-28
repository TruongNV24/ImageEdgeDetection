# Stage 6.2 - Cutoff Frequency Experimental Analysis

**Analysis date:** 2026-11-28

## 1. Experimental Methodology

This analysis uses only the validated 468-run CLI experiment data in:

- `results/experiments/experiment_results.csv`
- `results/experiments/summary_by_category.csv`

The audit report at `results/experiments/stage6_audit_report.md` was used to confirm dataset scope. The cutoff-sweep subset contains 288 rows:

- 36 images × 4 Gaussian R values
- 36 images × 4 Butterworth R values at n=2

The source data cover 36 images in six categories:

- `clear_edges`
- `many_details`
- `noisy`
- `low_contrast`
- `low_light`
- `overexposed`

Only `cutoff_sweep` rows with R=30, 60, 90, or 120 were used. Reported overall values are arithmetic means across the 36 images for each algorithm and R value. Category values are arithmetic means across the six images in that category.

The measured metrics are:

- Edge density: percentage of white pixels in the Otsu-thresholded edge map.
- Mean absolute raw response: mean absolute value of the signed filter response before edge-map thresholding.
- Response standard deviation: standard deviation of the signed raw response.
- Processing time: mean measured filter-and-post-processing time in seconds.

No experiment was rerun and no existing CSV or PNG file was modified.

## 2. Half-Gain Radius and Cutoff Frequency

R is the half-gain radius. It is not numerically identical to D0 for the Gaussian filter.

| R | Gaussian D0 = R / sqrt(2 ln 2) | Butterworth D0 = R, n=2 |
|---:|---:|---:|
| 30 | 25.479654 | 30.000000 |
| 60 | 50.959308 | 60.000000 |
| 90 | 76.438962 | 90.000000 |
| 120 | 101.918616 | 120.000000 |

**Theoretical interpretation:** Both filters are high-pass filters. Increasing R/D0 expands the region of the frequency plane that is suppressed, particularly near and below the cutoff. Higher-frequency components sufficiently above the cutoff are retained more strongly, while the exact transition differs by filter shape. The Butterworth n=2 transition is sharper than the Gaussian transition at the same matched half-gain radius. Gaussian D0 is converted from R to preserve matched half-gain; it is not numerically equal to R.

This theoretical statement is distinct from the measured Otsu edge-density values below.

## 3. Overall Measured Cutoff Effects

### 3.1 Edge Density

| Filter | R=30 | R=60 | R=90 | R=120 |
|---|---:|---:|---:|---:|
| Gaussian | 12.372621% | 11.104976% | 10.642391% | 10.256693% |
| Butterworth n=2 | 12.134351% | 10.966629% | 10.496786% | 10.195319% |

Both algorithms show a decreasing overall edge density as R increases:

- Gaussian decreased from 12.372621% at R=30 to 10.256693% at R=120, a 17.102% relative decrease.
- Butterworth decreased from 12.134351% at R=30 to 10.195319% at R=120, a 15.980% relative decrease.

The Butterworth values are slightly below the Gaussian values at R=30, 60, 90, and 120. The differences are 0.238270, 0.138346, 0.145605, and 0.061374 percentage points, respectively. Edge density is a post-Otsu threshold measurement and should not by itself be interpreted as a quality ranking.

![Overall edge density versus R](stage6_cutoff_analysis/edge_density_vs_R.png)

**Interpretation:** The measured overall trend is consistent with stronger high-pass suppression of broader low-frequency structures at larger cutoffs, leaving fewer structures above the fixed edge-detection threshold after Otsu thresholding. It does not establish that R=30 is objectively better; lower-cutoff results can contain more Otsu-selected edge pixels.

### 3.2 Mean Absolute Raw Response

| Filter | R=30 | R=60 | R=90 | R=120 |
|---|---:|---:|---:|---:|
| Gaussian | 9.696268 | 6.857787 | 5.208622 | 4.033507 |
| Butterworth n=2 | 9.607012 | 6.795964 | 5.177787 | 3.990036 |

Mean absolute response decreases monotonically for both algorithms:

- Gaussian: 58.4% decrease from R=30 to R=120.
- Butterworth: 58.5% decrease from R=30 to R=120.

![Mean absolute raw response versus R](stage6_cutoff_analysis/mean_absolute_response_vs_R.png)

**Interpretation:** The magnitude of the signed high-pass response decreases as R increases in the measured cutoff-sweep subset. This reflects less absolute response signal in the resulting image, not a change in pixel dimensions or a rerun of the original processing.

### 3.3 Response Standard Deviation

| Filter | R=30 | R=60 | R=90 | R=120 |
|---|---:|---:|---:|---:|
| Gaussian | 15.923436 | 11.612523 | 8.948454 | 6.984657 |
| Butterworth n=2 | 15.812967 | 11.504066 | 8.859776 | 6.870998 |

Response variation decreases with R:

- Gaussian decreased by 56.1% from R=30 to R=120.
- Butterworth decreased by 56.6% from R=30 to R=120.

**Interpretation:** A decreasing standard deviation indicates that the signed raw response becomes less variable at larger cutoff values. The observed reduction accompanies lower mean absolute response and lower overall edge density.

### 3.4 Processing Time

| Filter | R=30 | R=60 | R=90 | R=120 |
|---|---:|---:|---:|---:|
| Gaussian | 0.0344084 s | 0.0335865 s | 0.0335761 s | 0.0343862 s |
| Butterworth n=2 | 0.0399886 s | 0.0404353 s | 0.0401234 s | 0.0405860 s |

![Processing time versus R](stage6_cutoff_analysis/processing_time_vs_R.png)

The measured averages show no monotonic cutoff trend:

- Gaussian time changes only from 34.4084 ms at R=30 to 34.3862 ms at R=120.
- Butterworth time changes from 39.9886 ms at R=30 to 40.5860 ms at R=120.
- Butterworth averages are higher than Gaussian averages in all four measurements.

**Interpretation:** Processing time is not evidence of a meaningful theoretical R effect. The values are small, and machine/runtime variability is not controlled by repeats in this experiment. No practical time advantage or disadvantage can be assigned based on these averages alone.

## 4. Category-Specific Results

| Category | Gaussian R=30 | Gaussian R=120 | Butterworth R=30 | Butterworth R=120 | R=30 to R=120 change |
|---|---:|---:|---:|---:|---|
| Clear edges | 4.921341% | 2.407265% | 4.640452% | 2.383614% | Decrease: 51.1% Gaussian, 48.6% Butterworth |
| Many details | 27.051353% | 22.000376% | 26.579666% | 21.517499% | Decrease: 18.7% Gaussian, 19.0% Butterworth |
| Noisy | 14.914703% | 19.293976% | 14.874903% | 20.299085% | Increase: 29.4% Gaussian, 36.5% Butterworth |
| Low contrast | 10.916710% | 7.485199% | 10.583242% | 7.183011% | Decrease: 31.4% Gaussian, 32.1% Butterworth |
| Low light | 8.867518% | 7.430522% | 8.757655% | 7.327716% | Decrease: 16.2% Gaussian, 16.3% Butterworth |
| Overexposed | 7.564100% | 2.922821% | 7.370186% | 2.460988% | Decrease: 61.4% Gaussian, 66.6% Butterworth |

![Category-specific edge density versus R](stage6_cutoff_analysis/category_edge_density_vs_R.png)

### Clear Edges

Edge density decreases substantially as R rises. This category has the strongest relative decline for Gaussian after overexposed: 51.1%. Butterworth declines by 48.6%. Measured edge density falls continuously from R=30 to R=120.

**Possible explanation:** Strong low-frequency scene structure or filled regions may contribute more edge-map pixels at lower cutoffs. A larger cutoff can remove more such structures, although this data alone cannot prove visual edge quality.

### Many Details

Many-details images have the highest edge density among the categories at R=30 and remain highest at R=120. Gaussian falls from 27.051353% to 22.000376%; Butterworth falls from 26.579666% to 21.517499%.

**Possible explanation:** Fine spatial detail provides frequency content across a broad range, but increasing R can still remove more low- and mid-frequency structure, reducing the number of Otsu-selected pixels.

### Noisy

This is the only category whose mean edge density increases between R=30 and R=120:

- Gaussian: 14.914703% → 19.293976%
- Butterworth: 14.874903% → 20.299085%

It is not possible to conclude that this reflects better edge detection. A larger cutoff may preserve high-frequency noise components while suppressing lower-frequency content, and the Otsu threshold may select a larger fraction of the resulting response as edge pixels.

**Measured finding:** Butterworth is also 1.005109 percentage points higher than Gaussian at R=120.

### Low Contrast

Edge density decreases for both filters, 31.434% for Gaussian and 32.128% for Butterworth from R=30 to R=120. The category remains below many-details and noisy categories.

**Possible explanation:** Low contrast may limit the amplitude of meaningful edge and texture components. Larger cutoff and Otsu threshold interaction can reduce the fraction of pixels classified as edges.

### Low Light

Both filters show a smaller decline than low contrast:

- Gaussian: 8.867518% → 7.430522%
- Butterworth: 8.757655% → 7.327716%

**Possible explanation:** Low-light statistics may differ in noise and scene brightness, but no pixel-level quality ground truth is available to explain whether R=30 or R=120 retains more meaningful edges.

### Overexposed

Overexposed images show the largest relative cutoff decline:

- Gaussian: 7.564100% → 2.922821%, 61.359%
- Butterworth: 7.370186% → 2.460988%, 66.609%

**Possible explanation:** Saturated highlight regions may contain less useful low-frequency contrast. At larger cutoffs, the remaining edge responses may fall below or outside the resulting Otsu threshold, leaving fewer selected pixels.

## 5. Overall Comparison of Gaussian and Butterworth

At matched R values, the measured overall series are close:

- Mean absolute response differs little at each R.
- Response standard deviation differs little at each R.
- Overall edge density differs by 0.238270 percentage points or less across R=30–120.
- Butterworth processing time is approximately 5.6–6.9 ms slower on average than Gaussian.

The Butterworth edge-density values are lower than Gaussian at all four matched-R settings:

| R | Gaussian | Butterworth n=2 | Butterworth minus Gaussian |
|---:|---:|---:|---:|
| 30 | 12.372621% | 12.134351% | -0.238270 percentage points |
| 60 | 11.104976% | 10.966629% | -0.138346 percentage points |
| 90 | 10.642391% | 10.496786% | -0.145605 percentage points |
| 120 | 10.256693% | 10.195319% | -0.061374 percentage points |

These differences describe the current dataset and should not be generalized as filter-quality rankings. No ground-truth edge maps or perceptual-quality labels are present in the supplied data sources.

## 6. Frequency-Component Interpretation

### Theoretical Behavior

Increasing R or D0 expands the suppressed low-frequency region and moves the high-pass transition farther from the frequency-domain center. Frequencies near and below the cutoff are attenuated more strongly, while frequencies sufficiently above the cutoff pass more strongly. This describes filter response rather than Otsu-thresholded edge density. For matched half-gain radius R:

- Gaussian D0 is `R / sqrt(2 ln 2)`.
- Butterworth D0 is R.
- Butterworth n=2 has a sharper transition than Gaussian.

### Dataset Observations

- Overall raw-response magnitude and variation decrease as R increases.
- Overall edge density decreases as R increases.
- Five of six categories show lower edge density at R=120 than R=30.
- The noisy category is the exception and shows increasing edge density.
- Processing time does not show a consistent R trend.
- No clear visual-quality conclusion can be inferred solely from these metrics.

## 7. Limitations

- This is not a controlled runtime benchmark: processing time is measured in a single experiment run and may reflect system and scheduling variability.
- No repeated cutoff runs or confidence intervals are included in the cutoff CSV.
- Edge density is dependent on Otsu thresholding and is not a ground-truth edge-accuracy metric.
- Mean absolute response and response standard deviation are raw-response summary statistics, not localization or perceptual-quality measures.
- The noisy category's increase in edge density may include thresholded noise responses and cannot be labeled as improved edge detection.
- No GUI preprocessing results are included in this analysis.
- The category means use six images per category, so category-level variation is not reported by confidence intervals.
- No theoretical energy-retention calculation or image-spectrum analysis was added because it was not present in the supplied data sources.

## 8. Conclusion

Within the 468-run CLI experiment, increasing R produces a consistent decrease in overall measured edge density, mean absolute signed-response magnitude, and response standard deviation for both Gaussian and Butterworth n=2 high-pass filters. The same R=30 to R=120 change decreases edge density in five categories; the noisy category is an exception.

At matched R values, Gaussian and Butterworth n=2 produce closely matched overall response and edge-density trends. Butterworth does not show a systematic overall advantage in the measured metrics. Processing time is effectively flat for Gaussian and shows no meaningful monotonic trend for Butterworth.

The cutoff analysis is suitable for inclusion in the project report as an empirical trend analysis if it is presented with the limitations above. It should not be presented as proof that a particular cutoff is optimal or that higher edge density is better. D0 and R must be stated separately, and conclusions about retained frequency content must remain identified as theory rather than direct measurements.
