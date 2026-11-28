# Stage 6.4 - Butterworth Filter Order Analysis

**Analysis date:** 2026-11-28

## 1. Experimental Methodology

This analysis uses the validated Butterworth order-sweep subset in `results/experiments/experiment_results.csv`. The dataset configuration is:

- Filter: Butterworth high-pass filter
- R = 60
- D0 = 60
- n = 1, 2, 4
- 36 images across 6 categories
- 108 order-sweep rows: 36 images × 3 orders

The category aggregates in `results/experiments/summary_by_category.csv`, the existing `results/experiments/order_sweep/` PNG sheets, and the earlier Stage 6 audit/comparison reports were used for context. No experiment was rerun and no existing experimental data or PNG file was modified.

## 2. Theoretical Effects of Butterworth Order

The Butterworth high-pass response is:

```text
H(u,v) = 1 / (1 + (D0 / D(u,v))^(2n))
```

Increasing n makes the transition around D0 steeper. As n increases:

- Frequencies far below D0 are attenuated more strongly.
- Frequencies near D0 remain in a transition band, but the transition becomes narrower.
- Frequencies sufficiently above D0 pass with less attenuation.
- The response approaches an ideal high-pass filter, though no finite n creates an ideal discontinuous cutoff.

At D0, Butterworth amplitude response is 0.5 for any order n. Therefore, n changes transition steepness rather than the half-gain cutoff location.

A steeper Butterworth transition may affect detail and noise differently:

- It can produce stronger separation between low-frequency structure and higher-frequency detail.
- It may preserve or emphasize sharper high-frequency components.
- Stronger edge enhancement and a sharper transition can increase ringing or overshoot around step-like edges.
- It does not guarantee better edge detection; noise and overshoot may also become more visible.

Gaussian does not have an order parameter n. Its smooth frequency transition is controlled instead by D0 and is not varied through order in this experiment.

These statements are theoretical. They are not direct measurements of ringing or of image-quality correctness.

## 3. Overall Order-Sweep Results

### 3.1 Edge Density

| n | Mean edge density | Change from n=1 | Relative change |
|---:|---:|---:|---:|
| 1 | 11.431832% | — | — |
| 2 | 10.966629% | -0.465202 pp | -4.069% |
| 4 | 11.033938% | +0.067308 pp from n=2 | +0.614% |

Edge density decreases from n=1 to n=2, then increases slightly from n=2 to n=4. The n=1 result remains 0.397894 percentage points above n=4.

![Edge density versus n](stage6_order_analysis/edge_density_vs_n.png)

### 3.2 Mean Absolute Raw Response

| n | Mean absolute response | Absolute change from n=1 | Relative change |
|---:|---:|---:|---:|
| 1 | 6.372861 | — | — |
| 2 | 6.795964 | +0.423103 | +6.639% |
| 4 | 7.260348 | +0.887487 from n=1 | +13.926% |

Mean absolute response increases monotonically with n:

- n=1 to n=2: +6.639%
- n=2 to n=4: +6.833%
- n=1 to n=4: +13.926%

![Mean absolute response versus n](stage6_order_analysis/mean_absolute_response_vs_n.png)

### 3.3 Response Standard Deviation

| n | Response standard deviation | Absolute change from n=1 | Relative change |
|---:|---:|---:|---:|
| 1 | 10.688368 | — | — |
| 2 | 11.504066 | +0.815698 | +7.632% |
| 4 | 12.138369 | +1.450002 from n=1 | +13.566% |

Response standard deviation increases from n=1 to n=4. This means the signed response becomes more variable as order increases in the measured data.

![Response standard deviation versus n](stage6_order_analysis/response_standard_deviation_vs_n.png)

### 3.4 Processing Time

| n | Mean processing time | Change from n=1 | Relative change |
|---:|---:|---:|---:|
| 1 | 0.041401 s | — | — |
| 2 | 0.041046 s | -0.355 ms from n=1 | -0.859% |
| 4 | 0.040807 s | -0.000594 s from n=1 | -1.436% |

The n=2 mean is 0.041046 s. Processing time decreases slightly from n=1 to n=4.

The measured differences are very small:

- n=1 to n=2: approximately -0.355 ms
- n=2 to n=4: approximately -0.239 ms
- n=1 to n=4: approximately -0.595 ms

![Processing time versus n](stage6_order_analysis/processing_time_vs_n.png)

Because the experiment contains no repeated timing trials or uncertainty estimates, these values are descriptive and do not establish a significant performance trend.

## 4. Category-Specific Edge Density

| Category | n=1 | n=2 | n=4 | n=1 to n=4 change | Maximum-to-minimum range |
|---|---:|---:|---:|---:|---:|
| Clear edges | 3.429794% | 3.079351% | 3.118579% | -0.311216 pp | 0.350444 pp |
| Many details | 24.607722% | 23.616982% | 23.200607% | -1.407115 pp | 1.407115 pp |
| Noisy | 17.292722% | 17.755953% | 18.365669% | +1.072947 pp | 1.072947 pp |
| Low contrast | 9.038734% | 8.645566% | 8.685048% | -0.353686 pp | 0.393168 pp |
| Low light | 8.352470% | 8.064524% | 8.032163% | -0.320307 pp | 0.320307 pp |
| Overexposed | 5.869548% | 4.637400% | 4.801559% | -1.067988 pp | 1.232147 pp |

![Category-specific edge density versus n](stage6_order_analysis/category_edge_density_vs_n.png)

### Clear Edges

Edge density falls from n=1 to n=2, then rises slightly at n=4:

- n=1: 3.429794%
- n=2: 3.079351%
- n=4: 3.118579%

The n=1 to n=4 change is -0.311216 percentage points. The observed rebound at n=4 is small and does not establish improved edge continuity.

### Many Details

Many-details images show the largest edge-density range among categories: 1.407115 percentage points from n=1 to n=4. Edge density decreases monotonically:

- n=1: 24.607722%
- n=2: 23.616982%
- n=4: 23.200607%

This category is strongly affected, but lower edge density is not evidence of reduced detail quality or inferior detection.

### Noisy

Noisy images show an edge-density increase as n rises:

- n=1: 17.292722%
- n=2: 17.755953%
- n=4: 18.365669%

The n=1 to n=4 increase is 1.072947 percentage points. This may reflect greater sensitivity to high-frequency noise or threshold effects. It does not demonstrate improved noise rejection.

### Low Contrast

Low-contrast edge density decreases from n=1 to n=2 and rises slightly at n=4:

- n=1: 9.038734%
- n=2: 8.645566%
- n=4: 8.685048%

The n=1 to n=4 change is -0.353686 percentage points. The n=4 rebound is small and cannot be classified as an improvement.

### Low Light

Low-light edge density decreases across the order sweep:

- n=1: 8.352470%
- n=2: 8.064524%
- n=4: 8.032163%

The n=1 to n=4 change is -0.320307 percentage points. The category shows a small continuous decline rather than a sharp order effect.

### Overexposed

Overexposed edge density has the second-largest edge-density range:

- n=1: 5.869548%
- n=2: 4.637400%
- n=4: 4.801559%

The n=1 to n=4 change is -1.067988 percentage points, with a maximum-to-minimum range of 1.232147 percentage points. The category is substantially affected, but the n=4 rebound does not establish a quality advantage.

## 5. Category-Specific Absolute Response and Variation

The following tables summarize n=1, n=2, and n=4 averages for the remaining measured metrics.

### Mean Absolute Response

| Category | n=1 | n=2 | n=4 | n=1 to n=4 change |
|---|---:|---:|---:|---:|
| Clear edges | 1.909204 | 1.952509 | 2.177336 | +0.268132 |
| Many details | 15.852330 | 16.905390 | 17.883489 | +2.031160 |
| Noisy | 10.753417 | 11.752020 | 12.599873 | +1.846457 |
| Low contrast | 3.578713 | 3.759490 | 4.062695 | +0.483983 |
| Low light | 4.488598 | 4.809229 | 5.113505 | +0.624907 |
| Overexposed | 1.654903 | 1.597145 | 1.725185 | +0.070282 |

Mean absolute response increases from n=1 to n=4 in all six categories. The largest absolute increase is in many-details, followed by noisy.

### Response Standard Deviation

| Category | n=1 | n=2 | n=4 | n=1 to n=4 change |
|---|---:|---:|---:|---:|
| Clear edges | 5.888855 | 6.109312 | 6.426432 | +0.537576 |
| Many details | 22.042767 | 23.935686 | 25.197542 | +3.154775 |
| Noisy | 15.458285 | 16.915112 | 17.990598 | +2.532313 |
| Low contrast | 7.134345 | 7.614845 | 8.036437 | +0.902092 |
| Low light | 9.681790 | 10.461001 | 10.998060 | +1.316269 |
| Overexposed | 3.924163 | 3.988437 | 4.181150 | +0.256987 |

Response standard deviation increases from n=1 to n=4 in every category. Many-details has the largest absolute increase.

### Processing Time

| Category | n=1 | n=2 | n=4 | n=1 to n=4 change |
|---|---:|---:|---:|---:|
| Clear edges | 0.050278 s | 0.047176 s | 0.044620 s | -0.005658 s |
| Many details | 0.039226 s | 0.040091 s | 0.039811 s | +0.000584 s |
| Noisy | 0.039920 s | 0.040091 s | 0.040238 s | +0.000317 s |
| Low contrast | 0.039629 s | 0.039994 s | 0.040590 s | +0.000960 s |
| Low light | 0.040067 s | 0.039113 s | 0.040348 s | +0.000281 s |
| Overexposed | 0.039288 s | 0.039812 s | 0.039235 s | -0.000052 s |

No category shows a consistent monotonic processing-time trend across n=1, 2, 4. The category-level timing differences are small and not controlled benchmarks.

## 6. Visual Analysis

The existing order-sweep sheets were inspected for representative categories:

- Clear edges: n=1, n=2, and n=4 preserve the major contour shape. Differences are small in the representative sheet, without clear evidence that any order uniquely improves continuity.
- Many details: all orders produce dense edge maps. The n=1 and n=4 sheets appear close, and no consistent visual advantage for n=4 is apparent.
- Noisy: n=1, n=2, and n=4 retain substantial speckle-like edge responses. Higher n does not visibly remove noise in the representative noisy sheet.
- Low contrast: all orders are sparse. The order sweep does not create visibly stronger weak edges in the representative sheet.
- Low light: n=1, n=2, and n=4 produce similar spatial patterns, with differences too small to support a visual quality ranking.
- Overexposed: n=1 appears slightly more populated in the representative sheet than n=2 or n=4, but this visual density does not prove better edge correctness.

No controlled visual test or ground-truth edge mask is available. Therefore, possible ringing cannot be confirmed from these files. Sharper n=4 transition is a theoretical reason to expect increased ringing or overshoot, but the representative order-sweep sheets do not show a clearly identifiable ringing pattern attributable to n.

## 7. Which Categories Are Most Affected

For edge density:

1. Many details: 1.407115 percentage-point change from n=1 to n=4; 1.407115-point max-to-min range.
2. Overexposed: 1.067988 percentage-point change from n=1 to n=4; 1.232147-point max-to-min range.
3. Noisy: 1.072947 percentage-point increase from n=1 to n=4.

For mean absolute response, many-details and noisy have the largest n=1 to n=4 increases. For response standard deviation, many-details and noisy also show the largest increases.

These are descriptive category effects. No category is shown to have optimal n solely from edge-density or response metrics.

## 8. Limitations

- Edge density is dependent on Otsu thresholding and is not a ground-truth edge-quality metric.
- Mean absolute response and standard deviation do not measure edge localization or correctness.
- No repeated runs or confidence intervals support statistical significance testing.
- Processing times are single-run measured averages, not controlled benchmark results.
- No expert visual labels or ground-truth edge masks are available.
- Only n=1, 2, and 4 are evaluated at R=60/D0=60.
- The category averages contain six images per category.
- Visual sheets show representative category results rather than all 36 individual images.
- No ringing metric or artifact-specific measurement is included.
- No GUI or preprocessing ON/OFF results are included.

## 9. Academic Conclusions

At R=60/D0=60, increasing Butterworth order n is associated with:

- A non-monotonic overall edge-density change: n=1 11.431832%, n=2 10.966629%, n=4 11.033938%.
- Monotonically increasing mean absolute raw response: 6.372861 at n=1, 6.795964 at n=2, 7.260348 at n=4.
- Monotonically increasing response standard deviation: 10.688368 at n=1, 11.504066 at n=2, 12.138369 at n=4.
- Slightly lower measured processing time from n=1 to n=4.

The measured category effects are strongest for many-details and overexposed edge-density changes. Noisy edge density increases with n. Mean absolute response and standard deviation increase in every category.

The theoretical explanation supports a steeper transition and approach to ideal high-pass behavior as n increases. The n=4 result may be more sensitive to high-frequency structure and noise, but the measured edge-density and visual evidence do not establish n=4 as universally better or n=1 as universally worse.

This report is suitable for inclusion in an academic project report if the findings are labeled as measured Butterworth order-sweep trends with the limitations above. It should not claim statistical significance, optimal order, or confirmed ringing without additional evidence.
