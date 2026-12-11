# CRASAR official split at a fixed road-review budget

This supplement contains the frozen segment scores, reference labels, inspection lists and uncertainty analysis for 12 official test orthomosaics. It lets a reader reproduce the manuscript's comparisons from segment-level data on a CPU. Earlier project analyses had used this official split for other methods. The five scoring recipes and segment universe for this replay were frozen before extracting its new image features and joining labels for evaluation.

## Reproduce

Use Python 3.10 or later with NumPy, pandas and scikit-learn.

```sh
python reproduce_official.py
python check_frozen_scores.py
```

The first command verifies the frozen inputs and order, joins reference labels, checks both budgets, and independently recomputes every paired interval. Add `--points-only` for a quicker check. The second command rebuilds all five scoring functions from the raw water and road-color features and checks a separate post hoc analysis. Neither command requires an original image, network account or GPU. `SHA256SUMS.txt` lists the package files. The TIFF checksums and model-weight digest are included for provenance.

## Files

| File | Contents |
|---|---|
| `r1_freeze_inputs.json`, `frozen_six_for_harvey.json` | Frozen candidate-ID digest, model specifications, training provenance, smoothing and budget rules. Paths in the source manifests are project-relative identifiers. |
| `frozen_scores.csv.gz` | Original label-free CSV compressed losslessly, including geometric identities, validity measurements, water and CIELAB features and five scores per segment. The decompressed bytes match the stage-one score digest. |
| `stage1_locked_manifest.json`, `locked_inspection_lists.zip` | Full-order ID digest for every pool/method and all 20 original prefix CSVs with their original SHA-256 hashes. |
| `reference_labels.tsv.gz` | Unique segment ID, binary flooding label and majority damage category from the reference manifest. The stage-one dataset and reference labels are stored separately. |
| `r1_fullpool_summary.tsv`, `r1_drop_dominant_summary.tsv` | Counts at 5% and 10%, denominator and coverage definitions, subtype hits, average precision, and positive segments gained and lost relative to Water. |
| `r1_by_ortho_slots_and_hits.tsv`, `r1_turnover_vs_water.tsv` | Image-specific allocation and identities/ranks of positive segments gained and lost. |
| `r1_ortho_extraction_and_u2_audit.tsv` | Native resolution, target dimensions, TIFF checksum, candidate validity, and line and road-unit counts for each orthomosaic. |
| `r1_paired_bootstrap_vs_water.tsv` | Paired differences against Water, percentile intervals, valid draw counts and missing rates for 112 pool, budget, method and metric combinations. |
| `archived_water_scores.tsv.gz`, `posthoc_water_extractor_and_smoothing.tsv` | Legacy raw-geometry WaterBuf scores for the same official IDs and a post hoc cross-check of feature extraction and along-road smoothing. |
| `reproduce_official.py`, `check_frozen_scores.py`, `independent_audit.json` | Reproduction scripts and audit record. |

## Counting and uncertainty

The full pool contains 15,940 eligible segments. The 199 flooded segments (77 partially flooded and 122 totally flooded) belong to 23 affected U2 road units. U2 joins original road lines through degree-two nodes within each image. The 15,940 eligible segments cover 3,202 original road lines and 1,182 U2 units. The full geometry includes 1,192 units. A unit counts as discovered after at least one of its positive segments is selected. Image labels describe the visible extent of water on a road. They supply no measurement of water depth or vehicle passability.

Every method ranks the same segments by descending score, breaking ties by ascending segment ID. The review budget is the ceiling of the eligible segment count times the budget fraction. Against nonflood examples, subtype AP excludes the other flooding subtype. AP uses every distinct score threshold, grouping ties. The bootstrap samples road units with replacement within each fixed image, pairs methods on identical draws, recomputes the budget from the sampled segment count, and counts a repeated unit as a separate copy. An absent subtype makes that draw's subtype AP undefined. The interval is conditional on valid draws for the metric. The intervals estimate variation across units within these images.

## Image window validity

All 15,940 raw and aligned segment **centres** fell inside their source rasters. Complete window coverage requires a separate check. Across images, 327 segments have mean ribbon alpha below 0.65, 197 have a nodata fraction above 0.35, and 156 have less than 90% valid coverage in the central color window. These categories overlap. Three central windows contain zero valid pixels. All three belong to SteinhatcheeRiver and all have a nonflood reference label. They remained in the denominator with stored Lab channels set to zero before conversion. Their IDs are in `independent_audit.json`; the source per-image counts are in `r1_ortho_extraction_and_u2_audit.tsv`.

## Reproduction scope

This public directory reproduces the segment-level scoring and statistical evaluation from the archived water and colour features. Historical extraction of orthomosaics also used the source images, a fixed water-model checkpoint and project-specific helper modules. The optional [image extraction scripts](optional_pipeline/README.md) retain the measured ribbon geometry, model inference, and pixel readouts. The research submission preserves the original three pipeline scripts. Their SHA-256 digests identify the original versions used in the study. The standalone checks above implement the scoring and resampling directly.

| Historical pipeline step | Original file | SHA-256 |
|---|---|---|
| Paired resampling | `eval_r1_bootstrap.py` | `f15199b5b5099dcb5069ecd91ec25e3645433b4058f5702fc81e460bd44c1bf1` |
| Lock and score the inspection lists | `eval_r1_official12_frozen.py` | `2045df8a94383d6ab2d55daa85d1f192e008e333b2ceff86a4494f0b52ceec30` |
| Image feature extraction | `remote_r1_extract_official12.py` | `f602bc1ff11f213e8919843bf8b50e72f63ba9a373b0d0aa05006681b4321f2a` |

## Interpretation

At 5% (797 inspections), Water and Water + Lab recover 172 and 182 flooded segments, respectively, and reach 20 and 22 affected units. Their full-pool AP values are 0.7070 and 0.6325. The paired 95% intervals for the differences are [−5, 25] segments, [0, 6] units and [−0.2178, 0.0838] AP. Among nine images without a reference-positive segment, allocations increase from 284 to 366 while total false positives across all 797 inspections decrease from 625 to 615. This separates spatial allocation from total false alarms.

SteinhatcheeRiver supplies 187 of 199 positives. Removing it and reranking the remaining 13,625 segments leaves 12 positives on four affected units in two images. All five methods recover all 12 and all four affected units at both budgets. Subtype AP and its paired interval can vary markedly because these positives occupy so few units.

The historical 5% Water counts of 158 in the full pool and six in the reduced pool used the archived feature and its direct ranking. The current Water model smooths water log-odds along the original road line. Scoring archived and new features both ways gives the following **post hoc** comparison.

| 5% policy | Archived direct | Archived with smoothing | 0.20 m direct | 0.20 m with smoothing |
|---|---:|---:|---:|---:|
| Full pool, 797 inspections | 158 | 165 | 168 | 172 |
| Dominant image removed, 682 inspections | 6 | 5 | 11 | 12 |

A matched smoothing rule preserves a difference between the feature extractions. The 158-to-172 comparison combines changes in image extraction and scoring. These four cells do not identify a pure effect of target ground resolution across extraction pipelines.
