# Same-scale learned RGB rankings

These files reproduce the RGB and Water + RGB comparisons from segment-level logits for 30,124 road segments in 25 CRASAR-U-DROIDs orthomosaics. The four hurricane pools contain 14,184 segments. The full official pool contains 15,940. An overlapping sensitivity analysis removes the SteinhatcheeRiver orthomosaic and retains 13,625 segments, including 12 labeled flooded.

## Run the checks

With Python 3.10 or later, NumPy, pandas and scikit-learn, run the following commands in this directory. Both commands use only local files. The checks were run with Python 3.12.2, NumPy 1.26.4, pandas 2.2.2 and scikit-learn 1.4.2.

```sh
python3 reproduce_scores.py
python3 reproduce_intervals.py
```

The first command verifies the folds, frozen orders and lists, reconstructs the smoothed scores from the raw logits, and recomputes the point estimates and objective comparisons. The second verifies every paired interval. To check only one pool, use `python3 reproduce_intervals.py --pool 'Official-12'`. Neither command writes outputs. `SHA256SUMS.txt` records the SHA-256 digest of each input, script and this guide.

## Fitting and scoring

The RGB classifier uses the central 10 × 5 m road window sampled at 0.20 m per pixel. The 50 × 25-pixel RGB crop had invalid pixels set to zero before bilinear resizing to 224 × 112 pixels (height × width) and ImageNet normalization. Training used random horizontal and vertical flips and a 180° rotation, each with probability 0.5. Brightness, contrast and saturation factors were independently drawn from [0.85, 1.15] when the combined photometric augmentation was applied (probability 0.7).

The model started from torchvision ResNet-50 ImageNet-1K V1 weights with a one-logit output. All layers were trained for 12 epochs with batch size 64, AdamW, initial learning rate 0.0002, weight decay 0.0002, cosine decay to 0.000001 and gradient-norm clipping at 2. Binary cross-entropy used targets 0.01 and 0.99 and the fold-specific negative-to-positive count ratio clipped to [1, 3.5]. Each fit used seeds 42, 43 and 44 and retained the epoch-12 weights. Held-out Laura, Ida and Ian used 6,112, 4,395 and 2,231 training segments, respectively. Harvey and the official images used one three-seed fit on all 6,369 segments in the six development training images. The archive starts at inference outputs. The source orthomosaics, crop tensors and trained network weights are external to this score replay.

For the ensemble, take the arithmetic mean of the three **raw logits**. RGB smooths the resulting logit along the road. Water + RGB first averages it with the unsmoothed Water logit, then applies the same smoothing. For each segment, neighbors on the same image and original road line receive weights of 0.6 to the power of their segment-index distance (1 through 5). The final score weights the segment itself by 0.65 and the normalized neighbor average by 0.35. An isolated segment keeps its score.

Rank by decreasing score and break ties by ascending segment ID. The inspection quota is the ceiling of 5% or 10% of the pool size. A road unit is discovered when a selected flooded segment belongs to it. Subtype AP compares that subtype with nonflood segments and excludes the other flooded subtype. The original evaluation used labels to score the frozen rankings. A block of the original four-hurricane input contained label columns that were discarded before ranking. Here the ranking input and reference labels occupy separate files, and the score check verifies all locked lists before joining the labels.

## Files

| Files | Contents |
|---|---|
| `R02_fold_manifest.json`, `R02_segment_ids.tsv.gz` | Membership of the candidate pools and training folds, ID hashes, and quotas. Some hashes in the original manifest identify upstream source files. |
| `train_12weights_summary.json` | Four folds × three training seeds, checkpoint names and digests, training counts, class weights, epoch logs and the original software environment. |
| `r02_25orthos_crop_audit.tsv` | 25 per-image records with candidate counts, empty-window counts, crop checksums and discrepancies against the valid-pixel Lab means and fraction. These comparisons check window statistics. |
| `r02_locked_scores_nolabel.csv.gz` | One row per eligible segment, including image, road and segment identifiers, raw Water and per-seed RGB logits, ensemble logit, baseline scores and final smoothed RGB scores. |
| `r02_stage1_locked_manifest.json`, `locked_lists.zip` | Digest of the compressed score file, 48 digests of complete RGB orders and 96 original 5% and 10% prefix CSVs (six pools × two recipes × ensemble or three individual seeds × two budgets). |
| `reference_labels.tsv.gz` | The 30,124 unique IDs with binary and majority labels, drawn from the four-hurricane score archive and official-split reference labels. |
| `r02_main_summary_5pct_10pct.tsv`, `r02_per_seed_summary_5pct_10pct.tsv`, `r02_seed_range_summary.tsv` | 84 rows for the seven methods, 72 for individual RGB seeds and 24 for the ranges across those seeds. AP spans the full ranking and repeats at both budgets. |
| `r02_by_ortho_slots_and_hits.tsv` | 504 rows giving per-image budget allocation, flooded hits and road units discovered. The 11-image sensitivity pool repeats 11 official images. |
| `r02_pairwise_exchanges_with_rgb.tsv`, `r02_rank_agreement_with_rgb.tsv` | 180 pairwise hit/coverage comparisons among six methods and 144 agreement summaries for the four-, six- and seven-method sets. The seventh method is the lightness diagnostic. |
| `r02_paired_bootstrap_vs_water_and_lab.tsv` | 1,056 intervals for eight learned rankings versus Water and Water + Lab. AP rows carry budget code 5 and apply to the full ordering. |

The paired bootstrap resamples road units with replacement within each observed image, shares draws across methods, and recalculates the inspection quota from the drawn segment count. Each drawn copy of a unit counts separately. The 95% intervals use the 2.5th and 97.5th percentiles of finite differences over 5,000 draws per pool. Each interval row records its effective draw count. Bootstrap seeds, in the order Laura, Ida, Ian, Harvey, full official and reduced official, are 202612031 through 202612036. The training seeds measure variation between network fits, while the bootstrap measures within-image road-unit variation with the scores fixed.

At 797 slots in the full official pool, Water + RGB selected 188 flooded segments and 22 affected units, compared with 172 and 20 for Water. The paired intervals for the differences were [3, 33] segments and [0, 5] units. AP increased from 0.7070 to 0.8360, with a paired interval of [0.0023, 0.3210] for the difference. At 148 slots in Harvey, the same comparison gave 146 versus 145 flooded segments (difference interval [−2, 4]) and 41 versus 54 units ([−21, −3]).
