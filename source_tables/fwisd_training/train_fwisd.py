"""FWISD water training with a portable dataset/output path adapter."""
from __future__ import annotations
import argparse
import csv
import json
import random
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset
from torchvision.models.segmentation import deeplabv3_resnet101

import metrics_core as mc

TRAIN_SIZE = 640
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class FWISDWaterDataset(Dataset):
    def __init__(self, samples: List[Tuple[np.ndarray, np.ndarray]]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, msk = self.samples[idx]
        if np.random.rand() < 0.5:
            img, msk = img[:, ::-1], msk[:, ::-1]
        if np.random.rand() < 0.5:
            img, msk = img[::-1, :], msk[::-1, :]
        k = np.random.randint(0, 4)
        if k > 0:
            img, msk = np.rot90(img, k), np.rot90(msk, k)
        if np.random.rand() < 0.6:
            pil = Image.fromarray(img)
            pil = ImageEnhance.Brightness(pil).enhance(np.random.uniform(0.82, 1.18))
            pil = ImageEnhance.Contrast(pil).enhance(np.random.uniform(0.85, 1.18))
            pil = ImageEnhance.Color(pil).enhance(np.random.uniform(0.80, 1.20))
            img = np.asarray(pil, dtype=np.uint8)
        x = (np.ascontiguousarray(img).transpose(2, 0, 1).astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(x), torch.from_numpy(np.ascontiguousarray(msk)).float()

def train_clean_fwisd_frontend(epochs: int = 25, seed: int = 42) -> Tuple[Path, str]:
    ckpt_path = OUT_DIR / "deeplabv3_r101_water_fwisd_only.pt"
    log_path = OUT_DIR / "frontend_train_log.json"
    fm = json.loads((PHASE_A / "frontend_manifest.json").read_text(encoding="utf-8"))
    assert fm["crasar_windows_included"] == 0, "FORBIDDEN: CRASAR windows in external_only frontend!"
    assert fm["spacenet8_tiles_included"] == 0, "FORBIDDEN: SpaceNet-8 tiles in external_only frontend!"

    if ckpt_path.is_file() and log_path.is_file():
        meta = json.loads(log_path.read_text(encoding="utf-8"))
        if meta.get("epochs") == epochs and meta.get("seed") == seed and meta.get("crasar_windows_included") == 0:
            whash = mc.sha256_file(ckpt_path)
            print(f"[FRONTEND CACHE] Reusing verified clean FWISD frontend {ckpt_path} sha256={whash[:16]}", flush=True)
            return ckpt_path, whash

    seed_everything(seed)
    t0 = time.time()
    samples = []
    for t in fm["tiles"]:
        im = Image.open(t["image_path"]).convert("RGB").resize((TRAIN_SIZE, TRAIN_SIZE), Image.BILINEAR)
        ann = Image.open(t["mask_path"]).resize((TRAIN_SIZE, TRAIN_SIZE), Image.NEAREST)
        msk = np.isin(np.asarray(ann), [4, 10, 11]).astype(np.uint8)
        samples.append((np.asarray(im, dtype=np.uint8), msk))
    print(f"[FRONTEND] Loaded {len(samples)} pure FWISD (2024 Francine) tiles in {time.time()-t0:.1f}s (0 CRASAR, 0 SN8)", flush=True)

    dl = DataLoader(FWISDWaterDataset(samples), batch_size=8, shuffle=True, drop_last=True, num_workers=4, pin_memory=True)
    device = torch.device("cuda")
    model = deeplabv3_resnet101(weights="DEFAULT")
    model.classifier[4] = nn.Conv2d(256, 1, kernel_size=1)
    model.aux_classifier[4] = nn.Conv2d(256, 1, kernel_size=1)
    model = model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.8], device=device))
    scaler = torch.cuda.amp.GradScaler(enabled=True)

    loss_hist = []
    model.train()
    for ep in range(1, epochs + 1):
        tot = 0.0
        n_seen = 0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                out = model(x)
                pred, aux = out["out"][:, 0], out["aux"][:, 0]
                p_sig = torch.sigmoid(pred)
                inter = (p_sig * y).sum(dim=(1, 2))
                dice = 1.0 - (2.0 * inter + 1.0) / (p_sig.sum(dim=(1, 2)) + y.sum(dim=(1, 2)) + 1.0)
                loss = bce(pred, y) + 0.7 * dice.mean() + 0.3 * bce(aux, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.item()) * x.size(0)
            n_seen += x.size(0)
        sched.step()
        ep_loss = tot / max(1, n_seen)
        loss_hist.append({"epoch": ep, "loss": round(ep_loss, 5)})
        if ep in (1, 5, 10, 15, 20, epochs):
            print(f"  [FRONTEND] ep {ep:2d}/{epochs} | loss={ep_loss:.4f} | elapsed={time.time()-t0:.1f}s", flush=True)

    # Atomic save
    tmp_ckpt = ckpt_path.with_suffix(".pt.tmp")
    torch.save(model.state_dict(), tmp_ckpt)
    tmp_ckpt.replace(ckpt_path)
    whash = mc.sha256_file(ckpt_path)
    log_data = {
        "option": "external_only",
        "dataset": "FWISD_Hurricane_Francine_2024",
        "crasar_windows_included": 0,
        "spacenet8_tiles_included": 0,
        "initialization": "deeplabv3_resnet101(weights='DEFAULT')",
        "n_samples": len(samples),
        "epochs": epochs,
        "seed": seed,
        "train_size": TRAIN_SIZE,
        "elapsed_sec": round(time.time() - t0, 2),
        "weights_path": str(ckpt_path),
        "weights_sha256": whash,
        "loss_history": loss_hist,
    }
    log_path.write_text(json.dumps(log_data, indent=2), encoding="utf-8")
    print(f"[FRONTEND DONE] Saved {ckpt_path} sha256={whash[:16]} in {time.time()-t0:.1f}s", flush=True)
    del model, dl, opt, sched, scaler
    torch.cuda.empty_cache()
    return ckpt_path, whash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path,
                        help="FWISD directory containing img_dir and ann_dir")
    parser.add_argument("--output", required=True, type=Path,
                        help="Directory for a new checkpoint and training log")
    args = parser.parse_args()
    global PHASE_A, OUT_DIR
    OUT_DIR = args.output.resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if any((OUT_DIR / name).exists() for name in
           ["frontend_train_log.json", "deeplabv3_r101_water_fwisd_only.pt"]):
        parser.error("Choose a fresh output location for this training run.")
    rows = []
    with Path(__file__).with_name("training_tiles.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({k: str(args.data_root / row[k]) for k in ["image_path", "mask_path"]})
    manifest = {"crasar_windows_included": 0, "spacenet8_tiles_included": 0, "tiles": rows}
    with tempfile.TemporaryDirectory() as directory:
        PHASE_A = Path(directory)
        (PHASE_A / "frontend_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        train_clean_fwisd_frontend(epochs=25, seed=42)


if __name__ == "__main__":
    main()
