# Comparing methods across inspection objectives

Each row in `profile_values.tsv` describes one method on one candidate pool at one inspection budget. The four hurricanes contribute 40 rows. The official 12-image split and its 11-image sensitivity analysis contribute another 20. The sensitivity analysis omits the SteinhatcheeRiver image, which contains 187 of the official split's 199 flooded segments. The two official pools overlap. Laura, Ida and Ian supplied development evidence. Harvey tested frozen models, with one exception: the water-plus-lightness diagnostic was introduced after inspecting Harvey. Its parameters were fixed before scoring the official lists. This analysis compares existing method outputs; the research team had seen earlier results on the official split.

## Inputs and reproduction

Run the following command in this directory with Python 3.8 or later. The script reads the four-hurricane point estimates from the sibling `paired_bootstrap` directory and both pool summaries from `official_replay`. It regenerates all 60 profile rows and the four comparison tables. Python's standard library suffices.

```sh
python3 reproduce_decision_profiles.py --out recomputed
```

The optional `--project` argument reads the equivalent tables from the original analysis-project layout. Both routes reproduce the five distributed TSVs byte for byte.

## What the files measure

- `profile_values.tsv` gives the inspection quota, positive denominators, hits, road units with at least one positive hit, partially and totally flooded segment hits, and full-pool average precision (AP). AP uses the entire ordering and consequently repeats at the two budgets. Each positive segment has one of the two flooding labels, so the subtype counts sum to hits. The labels describe visible road-surface inundation.
- `method_rankings.tsv` ranks each measure from largest to smallest, retaining every tie. `primary_four` includes Water, B3 raw, B3 smoothed and Water + Lab. `sensitivity_five` adds Water + L*. The highest observed count for a given subtype answers a subtype-prioritization question; it does not establish a single preferred mix. Point-estimate ranks do not convey their sampling uncertainty.
- `rank_agreement.tsv` compares every pair of the five measures for the same methods in the same pool at the same budget. Four methods provide six pairwise comparisons, and five methods provide ten. Each comparison is counted once as concordant (C), discordant (D), tied only on the first (X) or second (Y) measure, or tied on both. Kendall's tau-b equals (C − D) / sqrt[(C + D + X)(C + D + Y)]. A constant measure makes tau-b undefined (`NA`). The comparisons are descriptive, use full-precision integer counts and the six-decimal source AP, and have no associated hypothesis tests.
- `pair_order_details.tsv` identifies each method pair, gives both observed values on each metric and states the direction of agreement. Keep rows with `includes_lightness=0` for the primary methods. On the full official pool at 5%, the three `hits` versus `ap_full` reversals are Water/B3 smoothed, Water/Water + Lab and B3 smoothed/Water + Lab. The other three pairs each involve B3 raw and agree on both measures.
- `pairwise_exchanges.tsv` gives the observed net change in segment hits and road units for B minus A. To compute rates, it orients the comparison toward the method with greater unit coverage. Hits gained and hits forgone are reported separately per additional net unit. Equal coverage gives an undefined rate. These aggregate differences compare two equal-size lists; they do not identify which individual substitutions caused a unit to appear or estimate the effort of a field inspection.

## Reading the results

| Pool | Hits vs. AP, 5% | Hits vs. AP, 10% |
|---|---:|---:|
| Laura | +0.707 | −0.236 |
| Ida | +0.183 | +0.183 |
| Ian | +0.548 | +0.183 |
| Harvey | +1.000 | 0.000 |
| Official full | 0.000 | −0.183 |
| Official excluding SteinhatcheeRiver | NA | NA |

The table uses the four primary methods. At 5% on the full official split, three of six method pairs agree on hits and AP and three disagree, with no tied pairs. Water leads on AP (0.7070). Water + Lab leads on hits (182 versus 172 for Water) and flooded road units (22 versus 20). This is a joint gain of five net hits per additional net unit. The paired 95% interval for the ten-hit difference spans −5 to +25. Adding the fifth method changes the top hit count to 183 (Water + L*), with the two color/lightness methods tied at 22 units. On the reduced split, all five methods find all 12 positive segments and all four flooded units at both budgets.

Ida illustrates ties that matter for method selection. At 5%, raw and smoothed B3 share the highest hit count (99), raw B3 leads on unit coverage (20), Water + Lab leads on AP (0.9067), and Water captures the most partially flooded segments (18). Harvey gives a contrasting case at 5%: all six primary method pairs agree on hits and AP. Yet B3 raw covers 53 flooded units with 141 hits and B3 smoothed covers 43 with 142 hits, giving one net hit forgone for ten additional net units. No common exchange rate or preferred method was fitted across disasters.
