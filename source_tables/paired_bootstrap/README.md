# Paired road-unit bootstrap and matched image-scale comparison

These files support the comparison of road-segment inspection lists at 5% and 10% of each hurricane's eligible roads. The primary contrast subtracts the Water result from Water + Lab. Positive differences in segment hits count additional annotated flooded segments, and positive differences in road coverage count additional road units with at least one flooded segment found. A road unit joins centerline pieces across unbranched degree-two nodes. Its identifier is local to its orthomosaic.

## Files

| File | Contents |
|---|---|
| `four_hurricane_full_scores.tsv.gz` | One row per eligible segment across 13 orthomosaics. The five final scores and the binary and original majority labels support recomputation of all bootstrap estimates. |
| `point_estimates_5pct_10pct.tsv` | 40 rows of original-pool counts, denominators and average precision (AP), for five rankings, four hurricanes and two budgets. |
| `paired_diffs_vs_water_5pct.tsv`, `paired_diffs_vs_water_10pct.tsv` | 112 rows each. Paired differences for four comparisons and seven measures per hurricane. The tables report the observed difference, percentile interval and number of valid draws. |
| `single_method_bootstrap_ci.tsv` | 280 method-specific estimates and intervals. Use the paired tables to compare methods on the same draws. |
| `three_event_scale_comparison.tsv` | Matched native- versus 0.20-m-grid 5% Water results for Laura, Ida and Ian. Each row describes its geometry and the evidence for its native footprint. |
| `reproduce_bootstrap.py` | Reads the distributed full-pool scores and recomputes the four bootstrap TSVs. |
| `bootstrap_audit_manifest.json` | Protocol seeds, eligible and flooded unit counts, image composition, software and hashes for 37 source inputs plus the nine additional geometries used to reconstruct the development units. |
| `reproduction_audit.json` | Independent rerun from the distributed score file, including TSV checksums and direct expansion checks. |
| `SHA256SUMS.txt` | SHA-256 checksums for the files in this directory. |

## Recompute the bootstrap tables

The tested environment used Python 3.12.2, NumPy 1.26.4, pandas 2.2.2 and scikit-learn 1.4.2. In this directory run

```sh
python3 reproduce_bootstrap.py --out recomputed
```

The script calculates the results from the compressed score file, writes the four TSVs to the output directory, and compares their bytes to the distributed tables. It also writes a JSON audit with its measured run time. The image-scale table is a separate descriptive comparison of existing rankings. Recreating native and metric imagery or fitting the image models requires upstream assets. The portable analysis starts with the final scores.

Each full-pool row contains `event`, `ortho`, `seg_id`, `u2_edge_id`, `label`, `maj_lbl` and five numeric ranking scores. The score columns are `score_water`, `score_b3_raw`, `score_b3_smoothed`, `score_water_lab` and `score_water_lstar`. Larger scores rank first. The export preserves the binary64 scores on a decimal round trip. A flooded label (1) denotes Partial Flooding or Total Flooding. The nonflood class (0) includes other annotated damage categories. The two subtype APs compare the indicated subtype with all nonflood segments, excluding the other flooded subtype. AP uses the full eligible pool for each comparison and therefore repeats at both budgets.

## Resampling and scope

Within each orthomosaic that has U eligible road units, draw U units independently with replacement. Carry all eligible segments of each drawn unit, including nonflood segments. Pool each event's sampled segments across its original images and rank them by the fixed scores. All five methods share the same draws. Each draw recalculates its budget as the ceiling of the budget fraction times the new segment count. Score ties at a budget boundary are resolved by segment ID, then by draw-copy index. AP groups tied scores.

Two draws of a road unit create two distinct copies. Finding a flooded segment on both copies contributes two discovered units. Multiple flooded hits within one copy contribute one discovered unit. Each event uses 5,000 draws. The reported paired intervals are the 2.5th and 97.5th percentiles of within-draw differences. They condition on the observed orthomosaics and fixed scores. They quantify uncertainty from sampled road units within these images. Generalization to new images or future hurricanes requires additional evidence. The proportions of positive or negative bootstrap differences are descriptive sign frequencies.

| Hurricane | Images | Eligible segments | Eligible units | Flooded units | Partial | Total | Seed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Laura | 2 | 1,837 | 115 | 11 | 29 | 41 | 202612031 |
| Ida | 1 | 1,974 | 122 | 46 | 100 | 406 | 202612032 |
| Ian | 6 | 7,413 | 898 | 24 | 120 | 6 | 202612033 |
| Harvey | 4 | 2,960 | 333 | 117 | 318 | 785 | 202612034 |

Laura, Ida and Ian were development events scored using event-held-out fits. Harvey furnished the historical check with previously frozen primary methods. The lightness-only Water + L* model was examined after the Harvey result was known. Its coefficients used source-event data.

All four 5% paired intervals for the change in total segment hits include zero. On Harvey, Water + Lab covered 15 fewer flooded road units than Water (95% interval −25 to −3), found 55 more partially flooded segments (+37 to +68), and found 60 fewer totally flooded segments (−73 to −42). On Ida the total-flooded count rose by 27 (+1 to +53). These differences refer to the subtype composition of a fixed inspection budget. AP is undefined when the target positive class is absent. The total-flooded AP intervals use 4,322 of 5,000 draws for Ian and 4,998 for Laura. Ian's six totally flooded segments occur on two road units in one image. All other reported intervals use all 5,000 draws.

## Checks against the manuscript and upstream inputs

The four distributed bootstrap TSVs match the originally generated files byte for byte. All 20 available 5% event-method rows and all 17 available 10% rows in the manuscript source table matched on slot count, segment hits, road units, subtype counts and full-pool AP at archival precision. The other three 10% entries (Water + L* on Laura, Ida and Ian) were newly calculated from the released scores. Treat those entries as new analyses. For each of 20 draws (five per event), all five methods were also checked by physically expanding every selected unit copy. Integer counts matched in all 100 comparisons. Maximum absolute AP difference was 3.33 × 10⁻¹⁶.

As originally issued, the input manifest listed 37 project files. Nine road-geometry files also entered the development unit mapping and were absent from that list. The updated audit records their hashes separately, includes the original manifest's hash and represents undefined AP with JSON null. The distributed score file already contains the resulting unit assignments. Historical Harvey predictions share 2,510 of the 2,960 current segment IDs. Only 1,339 match the raw-map geometry. Another 1,171 occur only under the aligned geometry, and 450 have no matching historical ID. A full-pool native-scale comparison requires recropping on the same raw-map geometry or verifying equivalent geometry and obtaining comparable scores for every segment. Filling the 450 missing IDs alone leaves 1,171 geometry mismatches. The scale table therefore covers Laura, Ida and Ian.
