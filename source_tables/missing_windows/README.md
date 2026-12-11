# Empty road-surface color windows

Each 10 m by 5 m central window has 1,250 pixels on the 0.20 m grid. An empty window has zero valid nonblack pixels (`lab20_vfrac = 0`). The archived extractor stored the OpenCV-encoded mean Lab as (0, 0, 0) for these segments. The model transformations convert this sentinel to (L*, a*, b*) = (0, −128, −128), an artificial predictor value. Segments remain eligible for ranking and retain their independent reference labels.

| Evaluation pool | Eligible | Empty | Flooded among empty | Empty in any archived top-5% list |
|---|---:|---:|---:|---:|
| Laura | 1,837 | 47 | 0 | 0 |
| Ida | 1,974 | 0 | 0 | 0 |
| Ian | 7,413 | 0 | 0 | 0 |
| Harvey | 2,960 | 63 | 15 | 0 |
| Official split | 15,940 | 3 | 0 | 0 |

Harvey's 15 positives were all annotated as totally flooded on the Lancaster image. The top-list check covers Water, B3 raw, B3 smoothed, Water + Lab and Water + L*. The Harvey lightness model was a post hoc diagnostic. Counts and observed labels for individual segments are in `empty_segments.tsv` and `archived_empty_by_method.tsv`.

## Water + Lab sensitivity

The alternative imputation uses the channel means of segments with nonempty windows in the applicable training fold. Every valid segment receives equal weight in computing each mean. The test event supplies neither color means nor fitting labels. Six designated source images define the training pool; leave-event-out development folds exclude images from the evaluated hurricane. Harvey and the official replay use all six source images. All ranking rules retain their frozen quota, tie breaker and along-road smoothing.

- `archived_zero` uses the archived scores. The script also reconstructs the original standardization and four-coefficient logistic model, verifies its full score vector to absolute tolerance 1e−8, and checks the ordered 5% segment IDs exactly.
- `mean_fixed_coefficients` replaces empty colors only at evaluation. All five pools gave the same 5% segment lists as their original Water + Lab rankings. The rest of the ordering could change.
- `mean_refit` replaces empty colors in both training and evaluation, fits the scaler and logistic regression afresh on the same training segments and labels, and applies the same smoothing. This is a post hoc sensitivity check.

In Ian, where the evaluation pool contained no empty windows, imputing 28 empty training segments before refitting changed 11 selected IDs. At 5%, hits fell from 121 to 119, road units from 23 to 21, and partially flooded hits from 115 to 113. All six totally flooded hits remained represented. Ida's hit count stayed at 98, while road units fell from 18 to 17. Harvey retained 140 hits and 39 units. The official split retained 182 hits and 22 units; full-ranking AP changed from 0.632493 to 0.623950. Under this sensitivity, handling missing colors can affect predictions for evaluation segments with valid color measurements.

## Reproduction

Run from this directory:

```sh
python3 -B reproduce_missing_windows.py --out recomputed
```

The script reads `four_hurricane_window_features.tsv.gz`, joins segment IDs to the distributed `../paired_bootstrap/four_hurricane_full_scores.tsv.gz`, and uses scores, features, labels and original smoothing code from `../official_replay/`. Dependencies are NumPy, pandas and scikit-learn (reference run used scikit-learn 1.4.2). The four result files contain the per-method archive checks, segment IDs and list membership, fold-specific donor counts and means, and changes in hits, coverage, subtype counts, AP and selected IDs. An optional `--refresh-from /path/to/cs_poe_revision` recreates the lightweight feature file from the original per-image extracts.
