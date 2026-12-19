"""Faz 3 (IP 3): MobileFaceNet + CurricularFace Egitim ve Acik Kume Degerlendirme.

Ozellikler:
- `docs/preprocessing_spec.json` ile tam uyumlu on-isleme (CLAHE + [-1, 1] norm).
- Tur bazli yatay cevirme (HorizontalFlip) kurali:
  * cattle_muzzle ve cattle_face -> KESINLIKLE KAPALI (asimetrik burun izi!).
  * sheep_face ve goat_face      -> ACIK (p=0.5).
- Transfer ogrenmesi destegi (`--init-weights`): Orn. Koyun -> Keci veya Sigir Yuz -> Koyun.
- Her epoch sonunda `val` uzerinde gercek Acik Kume metrikleri:
  * Top-1 (kayitli bireylerde dogru tanima),
  * FAR < %3 kosulunda en yuksek TRR (yabanciyi guvenli reddetme) ve onerilen esik tau.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

# datasets/preprocess.py modulunu ice aktar
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "datasets"))
from preprocess import PreprocessSpec, apply_clahe_lab, load_rgb_image  # noqa: E402
from model import CurricularFaceHead, build_embedder  # noqa: E402


FLIP_ALLOWED = {
    "cattle_muzzle": False,
    "cattle_face": False,
    "sheep_face": True,
    "goat_face": True,
}


def load_manifest_rows(manifest_path: Path, split: str) -> list[dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


class BiometricROIDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        spec: PreprocessSpec,
        species: str,
        is_train: bool,
        id_to_idx: dict[str, int] | None = None,
    ) -> None:
        self.rows = rows
        self.spec = spec
        self.species = species
        self.is_train = is_train
        self.allow_flip = is_train and FLIP_ALLOWED[species]
        self.id_to_idx = id_to_idx or {}

    def __len__(self) -> int:
        return len(self.rows)

    def _augment_rgb(self, img: np.ndarray) -> np.ndarray:
        if self.allow_flip and random.random() < 0.5:
            img = cv2.flip(img, 1)

        # Hafif parlaklik/kontrast degisimi
        if random.random() < 0.7:
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-15.0, 15.0)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # Hafif aci/olcek degisimi (+-10 derece)
        if random.random() < 0.6:
            h, w = img.shape[:2]
            angle = random.uniform(-10.0, 10.0)
            scale = random.uniform(0.90, 1.08)
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
            img = cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)

        # Hafif random crop (el/ip/arka plan ezberini azaltmak icin)
        if random.random() < 0.4:
            h, w = img.shape[:2]
            keep = random.uniform(0.84, 0.98)
            ch, cw = max(1, int(round(h * keep))), max(1, int(round(w * keep)))
            y0 = random.randint(0, max(0, h - ch))
            x0 = random.randint(0, max(0, w - cw))
            img = img[y0 : y0 + ch, x0 : x0 + cw]

        # Hafif random erasing (kucuk parca kapatarak dayaniklilik artirma)
        if random.random() < 0.25:
            h, w = img.shape[:2]
            eh = max(4, int(round(h * random.uniform(0.10, 0.22))))
            ew = max(4, int(round(w * random.uniform(0.10, 0.22))))
            ey = random.randint(0, max(0, h - eh))
            ex = random.randint(0, max(0, w - ew))
            img = img.copy()
            img[ey : ey + eh, ex : ex + ew] = 114
        return img

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        img_path = Path(row["image_path"])
        rgb = load_rgb_image(img_path)
        if self.spec.clahe_enabled:
            rgb = apply_clahe_lab(rgb, self.spec.clahe_clip_limit, self.spec.clahe_tile_grid)
        if self.is_train:
            rgb = self._augment_rgb(rgb)

        resized = cv2.resize(rgb, self.spec.embedder_size, interpolation=cv2.INTER_LINEAR)
        norm = (resized.astype(np.float32) - self.spec.norm_mean) / self.spec.norm_scale
        # PyTorch NCHW [3, 112, 112]
        tensor = torch.from_numpy(np.transpose(norm, (2, 0, 1))).contiguous()
        label = self.id_to_idx.get(row["animal_id"], -1)
        return tensor, label, row["animal_id"], row["role"]


@torch.no_grad()
def evaluate_open_set(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    gal_vecs: dict[str, list[np.ndarray]] = defaultdict(list)
    probes_known: list[tuple[str, np.ndarray]] = []
    probes_unknown: list[np.ndarray] = []

    for x, _, animal_ids, roles in loader:
        emb = F.normalize(model(x.to(device)), p=2, dim=1).cpu().numpy()
        for vec, cid, role in zip(emb, animal_ids, roles):
            if role == "gallery":
                gal_vecs[cid].append(vec)
            elif role == "probe_known":
                probes_known.append((cid, vec))
            elif role == "probe_unknown":
                probes_unknown.append(vec)

    if not gal_vecs or not probes_known:
        return {"top1_closed": 0.0, "best_tau": 0.65, "far_at_tau": 1.0, "trr_at_tau": 0.0}

    gal_ids = sorted(gal_vecs.keys())
    proto = []
    for cid in gal_ids:
        mean_v = np.mean(gal_vecs[cid], axis=0)
        mean_v /= max(np.linalg.norm(mean_v), 1e-12)
        proto.append(mean_v)
    gal_mat = np.stack(proto, axis=0)  # [G, 512]

    # Top-1 kapali kume basarisi (esik olmadan)
    known_mat = np.stack([v for _, v in probes_known], axis=0)
    known_sims = known_mat @ gal_mat.T
    best_idx = known_sims.argmax(axis=1)
    max_known_sim = known_sims.max(axis=1)
    top1_closed = float(
        np.mean([gal_ids[i] == probes_known[k][0] for k, i in enumerate(best_idx)])
    )

    # Acik kume esik taramasi (FAR < 0.03 hedefi)
    if probes_unknown:
        unk_mat = np.stack(probes_unknown, axis=0)
        max_unk_sim = (unk_mat @ gal_mat.T).max(axis=1)
    else:
        max_unk_sim = np.array([], dtype=np.float32)

    best_tau = 0.65
    best_score = -1.0
    best_far = 1.0
    best_trr = 0.0

    for tau in np.linspace(0.30, 0.90, 61):
        far = float(np.mean(max_unk_sim >= tau)) if max_unk_sim.size > 0 else 0.0
        trr = 1.0 - far
        tar = float(
            np.mean(
                [
                    (max_known_sim[k] >= tau) and (gal_ids[best_idx[k]] == probes_known[k][0])
                    for k in range(len(probes_known))
                ]
            )
        )
        # FAR < 0.03 saglayan noktalar arasinda TAR + TRR en yuksek olan esigi sec
        if far <= 0.03 and (tar + trr) > best_score:
            best_score = tar + trr
            best_tau = float(round(tau, 3))
            best_far = far
            best_trr = trr

    return {
        "top1_closed": round(top1_closed, 4),
        "best_tau": best_tau,
        "far_at_tau": round(best_far, 4),
        "trr_at_tau": round(best_trr, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MobileFaceNet + CurricularFace egitimi")
    parser.add_argument("--species", required=True, choices=list(FLIP_ALLOWED.keys()))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--backbone", default="mobilefacenet", choices=["mobilefacenet", "mobilenet_v2"])
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--scale", type=float, default=64.0)
    parser.add_argument("--backbone-lr-mult", type=float, default=1.0)
    parser.add_argument("--init-weights", type=Path, default=None)
    parser.add_argument(
        "--balance-ids",
        action="store_true",
        help="Use 1/sqrt(count[animal_id]) WeightedRandomSampler to counter domain/ID imbalance (e.g. goat).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=(0 if os.name == "nt" else 2),
        help="DataLoader worker sayisi (Linux/Colab'da 2 hizlandirir)",
    )
    parser.add_argument("--max-steps", type=int, default=0, help="0=tum epoch, >0 ise smoke test")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    spec = PreprocessSpec.from_json()
    train_rows = load_manifest_rows(args.manifest, "train")
    val_rows = load_manifest_rows(args.manifest, "val")
    if any(r.get("needs_detector_crop", "").lower() == "true" for r in train_rows[:5]):
        print(
            "[UYARI] Manifestteki gorseller `needs_detector_crop=True` isaretli. "
            "Koyun/keci egitiminde once YOLOX-Nano ROI kirpmasi yapilmalidir!"
        )

    train_ids = sorted({r["animal_id"] for r in train_rows})
    id_to_idx = {cid: i for i, cid in enumerate(train_ids)}

    train_ds = BiometricROIDataset(train_rows, spec, args.species, is_train=True, id_to_idx=id_to_idx)
    val_ds = BiometricROIDataset(val_rows, spec, args.species, is_train=False)
    if args.balance_ids:
        id_counts = Counter(r["animal_id"] for r in train_rows)
        sample_weights = [1.0 / (float(id_counts[r["animal_id"]]) ** 0.5) for r in train_rows]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_rows), replacement=True)
        print(
            f"ID-balanced sampling enabled: {len(id_counts)} IDs "
            f"(min={min(id_counts.values())}, max={max(id_counts.values())} imgs/ID)"
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_embedder(
        backbone=args.backbone,
        embedding_dim=512,
        pretrained=not args.no_pretrained,
        dropout=args.dropout,
    ).to(device)
    print(f"Embedder backbone: {args.backbone} | params: {sum(p.numel() for p in model.parameters()):,}")
    if args.init_weights and args.init_weights.exists():
        state = torch.load(args.init_weights, map_location=device, weights_only=True)
        init_backbone = state.get("backbone", "mobilefacenet") if isinstance(state, dict) else "mobilefacenet"
        if init_backbone == args.backbone:
            model.load_state_dict(state["model"] if "model" in state else state, strict=False)
            print("Transfer ogrenmesi baslatildi:", args.init_weights)
        else:
            print(f"Skipping init_weights (backbone mismatch: {init_backbone} != {args.backbone})")

    head = CurricularFaceHead(512, len(train_ids), margin=args.margin, scale=args.scale).to(device)
    head_params = list(model.head.parameters()) if hasattr(model, "head") else []
    head_param_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_param_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * args.backbone_lr_mult},
            {"params": head_params + list(head.parameters()), "lr": args.lr},
        ],
        weight_decay=5e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    criterion = nn.CrossEntropyLoss()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_top1 = -1.0
    best_trr = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        head.train()
        total_loss = 0.0
        steps = 0
        for x, y, _, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            emb = model(x)
            logits = head(emb, y)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1
            if args.max_steps > 0 and steps >= args.max_steps:
                break

        scheduler.step()
        avg_loss = total_loss / max(1, steps)
        val_metrics = evaluate_open_set(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": round(avg_loss, 4), **val_metrics}
        history.append(row)
        print(json.dumps(row))

        is_better = (val_metrics["top1_closed"] > best_top1) or (
            val_metrics["top1_closed"] == best_top1 and val_metrics["trr_at_tau"] > best_trr
        )
        if is_better:
            best_top1 = val_metrics["top1_closed"]
            best_trr = val_metrics["trr_at_tau"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "backbone": args.backbone,
                    "species": args.species,
                    "metrics": row,
                },
                args.out_dir / f"mfn_{args.species}_best.pt",
            )
        if args.max_steps > 0:
            break

    (args.out_dir / f"mfn_{args.species}_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
