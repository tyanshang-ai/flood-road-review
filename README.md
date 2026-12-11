# Flooded-road review at a fixed inspection budget

This archive reproduces a study of how many flooded road segments and distinct affected road units an analyst would see in a ranked list of fixed length. The reference labels describe the visible extent of flooding in aerial imagery. The analysis does not estimate vehicle passability, water depth or time saved.

## Reproduce the results

Use Python 3.12 in a virtual environment. The versions below match the CPU replay environment. From the repository root run

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The default run checks the frozen official rankings, learned RGB point estimates, independent Dorian evaluation, objective comparisons, missing-pixel analysis, crop geometry and FWISD training manifest. It uses bundled segment tables and does not download imagery or weights. To also recompute the four-hurricane, official, learned-RGB and Dorian paired intervals, run

```sh
python reproduce.py --full
```

The utility stops on the first failed check. Regenerated tables are written to a temporary directory and compared with their reference copies. Individual module READMEs give standalone commands, definitions, uncertainty procedures and seeds. The three RGB training seeds were 42, 43 and 44. Each bootstrap analysis uses its own archived seeds.

## What is included

- [Source table index](source_tables/SOURCE_INDEX.md) identifies the eligible populations, method comparisons and data files. Some historical lineage paths refer to the original analysis workspace.
- [Official replay](source_tables/official_replay/) covers one pooled budget across 12 images and its sensitivity analysis after removing one image. This official split had been used previously.
- [Learned-RGB evaluation](source_tables/learned_rgb/) checks 30,124 segment scores, frozen rankings and comparisons using stored model outputs. The archive does not retrain the four folds from source imagery.
- [Dorian evaluation](source_tables/dorian_replay/) checks the frozen ranking for 400 sampled segments and the adjudicated outcomes for 374 readable segments. It includes aggregate agreement between readers and does not identify them.
- [Inspection lists](inspection_lists/) contains the 10% prefixes for four primary methods on the four-hurricane evaluation. The frozen Harvey model coefficients are in `frozen_harvey_model.json`.

Raw aerial images, example crops, model checkpoints, manuscript files, private correspondence and individual annotator records are excluded. Components that require separately obtained data or weights are documented in their module READMEs. For attribution and the applicable terms for each source, see [THIRD_PARTY.md](THIRD_PARTY.md) and [LICENSE.md](LICENSE.md).
