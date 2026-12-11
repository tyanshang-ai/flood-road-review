# Road segments in the first 10% of each review list

The gzip-compressed TSV contains one row per selected segment per ranking. Its 5,680 rows cover 16 lists and 2,120 distinct segments. To recover a list, filter by `event` and `ranking`, then sort by integer `rank` ascending. The first 5% is a prefix of the same list. The cutoffs below refer to the full eligible pool for that event.

| Event | 5% | 10% | Evaluation |
|---|---:|---:|---|
| Laura | 92 | 184 | Held-out development event |
| Ida | 99 | 198 | Held-out development event |
| Ian | 371 | 742 | Held-out development event |
| Harvey | 148 | 296 | Frozen historical check |

`Water` uses the along-road-smoothed water score. `B3 raw` and `B3 smoothed` use the fixed water–color rule. `Water + Lab` adds mean color within the mapped road window and applies along-road smoothing. All four used the explicit 0.20 m grid. The `score` column reproduces each method's archived ranking score on its original scale. Values across methods can have different units. This export covers the four primary rankings. It excludes the post hoc lightness model and segment scores outside the top 10%. Computing full-pool average precision requires those additional scores.

`segment_id` identifies an orthomosaic, an original map-line identifier prefix, and a segment index. `road_unit_id` identifies a chain of original lines joined through nonbranching endpoints within an orthomosaic. The `reference_class` field preserves the released class strings as assigned to segments by the study's point-sampling procedure. Count a segment as a hit if its class is `Partial Flooding` or `Total Flooding`. Count each road unit containing a hit once per list. One segment can occur in several methods' lists.

We verified all 32 original 5% and 10% list files against their recorded SHA-256 hashes. All 16 top-5% segment-ID sequences matched the corresponding top-10% prefix in full and in order. From the exported TSV, all 32 combinations of event, method and budget reproduced their published counts of segment hits, partial hits, total hits and covered flooded units.

**Provenance.** Development lists come from `road_budget_joint_probe/round7_spatial_coloc_5x5/locked_lists` and the corresponding segment labels from `round6_target_color_fullpool/ortho_data`. Harvey lists and labels come from `road_budget_joint_probe/round8_harvey_frozen_verify`. The label strings derive from annotations by Manzini, Perali, Karnik and Murphy and the Center for Robot-Assisted Search and Rescue. The released CRASAR-U-DROIDs dataset is licensed CC BY 4.0. Original roads are based on OpenStreetMap contributors' data. [CRASAR-U-DROIDs](https://huggingface.co/datasets/CRASAR/CRASAR-U-DROIDs) · [Road assessment paper](https://doi.org/10.1609/aaai.v40i46.41248) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [OpenStreetMap attribution](https://www.openstreetmap.org/copyright)
