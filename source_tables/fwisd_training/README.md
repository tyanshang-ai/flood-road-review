# FWISD floodwater detector training evidence

This companion to Appendix B documents the detector used by all ranking methods with a floodwater input. The archive records one training run on 477 Hurricane Francine tiles. Its inputs comprised 237 tiles with more than 500 flooded pixels, 160 zero-flooded-pixel tiles containing dry road, and 80 other zero-flooded-pixel tiles. The archived paths place 359 tiles under the provider's train directories (180 positive, 122 dry-road negative, 57 other negative) and 118 under its val directories (57 positive, 38 dry-road negative, 23 other negative). The study used all 477 for training. The selection script tests image existence and pixel counts across the supplied screening CSV. It does not filter on the provider's split name. Use the relative image path to identify a tile: 17 filename stems occur in both directories. All 477 RGB image digest prefixes are distinct.

## Audit the run

Unzip this archive into one directory and run the following command there with Python 3.

```sh
python3 verify_evidence.py
```

- `training_tiles.csv` lists each selected RGB tile and mask in the original training-manifest order. Paths are relative to the FWISD dataset root. The final two columns contain the original first 16 hexadecimal digits of SHA-256. The CSV preserves the recorded pixel counts and dry-road flags. Its stratum and one-based row number were derived for this release.
- `frontend_train_log.json` reproduces the archived log, including the mean loss for every epoch, elapsed time, random seed and checkpoint digest. The only field edited for release is the machine-specific directory in `weights_path`, replaced by the checkpoint filename. The log records training loss. Per-tile physical ground sampling distances were unavailable.
- `train_fwisd.py` contains the dataset class, preprocessing constants, seed function and complete training function from `phase_b1_clean_water_and_features.py`. Their source text is preserved. A release entry point maps local FWISD files from the CSV into the original function's manifest format and lets the caller select an output directory. `metrics_core.py` contains that function’s original local checksum dependency.
- `tile_selection.py` preserves the original selection statements from `phase_a_split_audit.py` in a callable accepting the dataset root and screening CSV. The two negative strata were shuffled in sequence with the same seed-42 generator. The deposited CSV directly specifies the historical run without requiring the entire screening table.
- `source_sha256.tsv` identifies the historical project files by relative path and SHA-256. `SHA256SUMS` covers the release files. The recorded checkpoint SHA-256 is `9253fbb2d6a78e6599c0ca25017e219c6b927052843298518d10c7690ebdce40`.

## Using the data or checkpoint

FWISD dataset reference: Xue and Jin, “FWISD: Flood and Waterfront Infrastructure Segmentation Dataset with Model Evaluations,” [dataset publication](https://doi.org/10.3390/rs18020281). Obtain the training RGB PNGs and indexed masks from the dataset provider. They and the trained checkpoint are external to this archive. Reviewers with a local copy can check the image/mask digests and, optionally, the archived checkpoint digest.

```sh
python3 verify_evidence.py --data-root FWISD
python3 verify_evidence.py --checkpoint deeplabv3_r101_water_fwisd_only.pt
```

To repeat training, install NumPy, Pillow, and matching CUDA-enabled PyTorch and torchvision packages with DeepLabV3-ResNet101 and its default initialization weights. With `img_dir/{train,val}` and `ann_dir/{train,val}` present beneath `FWISD`, start a fresh run:

```sh
python3 train_fwisd.py --data-root FWISD --output reproduced_water_model
```

Training uses a CUDA device and the historical data order, augmentations, optimizer, loss, and 25-epoch schedule. The saved digest identifies the specific archived checkpoint. New runs may differ with CUDA kernels, hardware or library versions. This release was checked against the project code and archived log without retraining the detector. The other modules in this repository provide the ranking inputs and evaluation scripts.
