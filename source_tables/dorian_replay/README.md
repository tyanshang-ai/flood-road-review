# Hurricane Dorian independent flood evaluation

Run `python3 reproduce_dorian.py` from this directory. The script uses the Python standard library and reads the files beside it. It verifies the full frozen ranking for each of 13 methods, every cell of the two outcome tables, the four block counts and both summaries of initial reader agreement.

## Evaluation sample

The evaluation uses six NOAA aerial tiles from the 7 September 2019 flight over Ocracoke and Hatteras, North Carolina, and drivable roads from the 1 September 2019 OpenStreetMap snapshot. Four preregistered 1-km grid cells each contributed 100 road segments. Eighty-four neighboring segments supplied same-road smoothing context. Each of two readers independently labeled the 400 candidates. They agreed on 246 four-class labels. A separate adjudication pass assigned a final label to each of the other 154 segments. The final sample includes 100 dry, 234 partially flooded, 40 totally flooded and 26 unreadable segments. Imagery comes from NOAA's National Geodetic Survey. Road geometry is derived from © OpenStreetMap contributors under the ODbL. [NOAA Hurricane Dorian imagery](https://storms.ngs.noaa.gov/storms/dorian/index.html) · [OpenStreetMap attribution](https://www.openstreetmap.org/copyright)

## Data and calculations

| File | Contents |
|---|---|
| `segments.tsv.gz` | One row per candidate with its public road-segment ID, site, block, junction-to-junction road unit, final four-class reference label and 13 frozen scores. |
| `dorian_preregistration_manifest_20261204.json`, `dorian_stage1_locked_manifest.json` | Sampling rules, selected blocks, selection order, frozen settings and pre-label ranking fingerprints. |
| `initial_confusion.tsv`, `agreement.json` | Aggregate four-class reader-by-reader counts and pre-adjudication agreement. Binary agreement combines partial and total flooding among the 342 segments both readers considered readable. |
| `dorian_main_results_5pct_10pct.tsv` | Full-sample results for the six primary rankings and seven controls. The controls cover Water + L* and both RGB-based rankings under each individual training seed. |
| `dorian_drop_max_block_sensitivity.tsv`, `dorian_per_block_label_distribution.tsv` | Results after omitting the block with the most positive segments, and final class counts for each block. |
| `dorian_random_expectations.tsv` | Exact expected metrics for a uniformly random ranking without replacement, at 19 and 38 inspections. |
| `dorian_paired_uncertainty.tsv` | Paired percentile intervals from block-stratified road-unit resampling for the color-image classifier (RGB) relative to Water and Water + Lab. |
| `SHA256SUMS.txt` | Checksums for the supplement files. |

The pre-label full-order hashes use the UTF-8 segment IDs in descending score order with ascending ID breaking ties, one ID and one newline per row. The evaluator removes unreadable segments and sets the review budget to the ceiling of the readable count times the budget fraction. This gives 19 and 38 inspections among 374 readable segments. A unit counts as covered if the inspection list includes at least one flooded segment in that unit. Average precision uses all readable segments and groups tied scores at the same threshold. The omission analysis repeats those steps after dropping Hatteras_G45_22, which contains 88 of the 274 positives.

## Dorian random-order reference and sampling uncertainty

Run `python3 reproduce_dorian_uncertainty.py` with Python 3 and NumPy 1.22 or later to check both tables. The archived calculations used NumPy 1.26.4. Add `--write` to regenerate them.

For a uniform permutation of N readable segments with P flooded, the expected number found in K inspections is KP/N. The same rule applies separately to partial and total flooding. For affected road unit u with m flooded segments, the probability of finding at least one is 1 − C(N−m,K)/C(N,K). Summing over all affected units gives expected coverage. Average precision for a uniform random order has exact mean [H_N + (P−1)(N−H_N)/(N−1)]/N, where H_N is the sum of the reciprocals of ranks 1 through N. Conditional on rank r being positive, its expected precision is [1 + (r−1)(P−1)/(N−1)]/r. Averaging these conditional precisions over r gives the stated formula. On these data prevalence is 0.732620 and the random-order AP mean is 0.736565.

The paired analysis was added after the frozen rankings had been scored. It uses all 374 readable segments. The four blocks contribute 8, 13, 8 and 8 represented road units, respectively, in alphabetical block order. One of the original 38 units contains only unreadable segments. Every unit belongs to one block. With seed 202612041 (NumPy PCG64), we drew each block's original number of readable road units with replacement 5,000 times, sharing each draw across methods. All readable segments of a drawn unit enter together and each draw of the same unit counts as a separate copy for coverage. We recompute the budget from the draw's pooled segment count, round up, and rank by frozen score, segment ID and copy index. AP groups all equal scores at the same precision threshold. The intervals are the 2.5th and 97.5th percentiles of paired differences with linear interpolation. Both methods use the same inspected-segment budget within a draw. The uncertainty describes within-block road composition with the four blocks, labels and fitted models held fixed. All 5,000 paired draws had defined AP.
