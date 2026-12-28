"""
SerpentID MobileNetV4 training pipeline.

IMPORTANT:
- Uses only labelled photos in Snake_Images/<species_folder>/.
- Does not invent images or labels for missing species.
- A class with one photo cannot have an independent validation example.
- Validation accuracy is not a guaranteed deployment accuracy.
Run: python train_mobilenetv4.py --epochs 30 --batch-size 16
""" 
import argparse, json, random, re, hashlib, csv
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image, ImageFile
import timm
from timm.data import resolve_model_data_config, create_transform
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ImageFile.LOAD_TRUNCATED_IMAGES = True
ROOT = Path(__file__).parent
IMAGE_ROOT = ROOT / "Snake_Images"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)
MODEL_NAME = "mobilenetv4_conv_medium.e500_r256_in1k"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def norm(s):
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())

def load_reference_names():
    import pandas as pd
    book = ROOT / "data" / "Indian_Snake_Identification_Dataset_56_Species.xlsx"
    if not book.exists(): return {}
    df = pd.read_excel(book, sheet_name="Snake Reference")
    return {norm(r["Scientific name"]): str(r["Scientific name"]).strip()
            for _, r in df.iterrows() if str(r.get("Scientific name", "")).strip()}

def audit_dataset():
    reference = load_reference_names()
    rows, class_counts = [], {}
    for folder in sorted(p for p in IMAGE_ROOT.iterdir() if p.is_dir()):
        imgs = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        canonical = reference.get(norm(folder.name), folder.name.replace("_", " "))
        class_counts[canonical] = len(imgs)
        rows.append((folder, canonical, imgs))
    all_names = set(reference.values())
    missing = sorted(all_names - set(class_counts))
    with (REPORT_DIR / "dataset_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["species", "image_count"])
        w.writerows(sorted(class_counts.items()))
        for name in missing: w.writerow([name, 0])
    return rows, missing

class SnakeDataset(Dataset):
    def __init__(self, records, transform):
        self.records, self.transform = records, transform
    def __len__(self): return len(self.records)
    def __getitem__(self, i):
        path, label = self.records[i]
        with Image.open(path) as im: image = im.convert("RGB")
        return self.transform(image), label

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    if not IMAGE_ROOT.exists(): raise SystemExit("Snake_Images folder not found.")

    rows, missing = audit_dataset()
    records_by_class = {}
    for folder, name, imgs in rows:
        if imgs: records_by_class[name] = imgs
    labels = sorted(records_by_class)
    if len(labels) < 2: raise SystemExit("Need images from at least two species folders.")
    class_to_idx = {name:i for i,name in enumerate(labels)}
    train_records, val_records = [], []
    singleton = []
    for name, imgs in records_by_class.items():
        paths = list(imgs); random.shuffle(paths)
        if len(paths) >= 2:
            n_val = max(1, int(round(len(paths) * 0.20)))
            n_val = min(n_val, len(paths)-1)
            val_records.extend((p, class_to_idx[name]) for p in paths[:n_val])
            train_records.extend((p, class_to_idx[name]) for p in paths[n_val:])
        else:
            train_records.append((paths[0], class_to_idx[name]))
            singleton.append(name)

    print(f"Images: {sum(len(v) for v in records_by_class.values())}")
    print(f"Classes with photos: {len(labels)} / 56")
    print(f"Classes missing entirely: {len(missing)}")
    print(f"Classes with one photo (no independent validation): {len(singleton)}")
    print(f"Train: {len(train_records)} | Validation: {len(val_records)}")
    if missing: print("Missing species:", ", ".join(missing))
    if singleton: print("Singleton classes:", ", ".join(singleton))
    if len(train_records) < 40:
        print("WARNING: Extremely small dataset. A reliable 56-class accuracy target cannot be established.")

    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=len(labels))
    config = resolve_model_data_config(model)
    train_tf = create_transform(**config, is_training=True)
    eval_tf = create_transform(**config, is_training=False)
    train_ds, val_ds = SnakeDataset(train_records, train_tf), SnakeDataset(val_records, eval_tf)
    counts = Counter(y for _, y in train_records)
    sample_weights = [1.0 / counts[y] for _, y in train_records]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                              num_workers=args.workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=torch.cuda.is_available())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training device:", device)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    best_acc, best_state, patience, stale = -1.0, None, 8, 0

    for epoch in range(args.epochs):
        model.train(); running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(x); loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
            running += loss.item() * x.size(0)
        scheduler.step()
        model.eval(); ys, ps = [], []
        with torch.inference_mode():
            for x, y in val_loader:
                logits = model(x.to(device))
                ps.extend(logits.argmax(1).cpu().tolist()); ys.extend(y.tolist())
        val_acc = accuracy_score(ys, ps) if ys else 0.0
        train_loss = running / max(1, len(train_ds))
        print(f"Epoch {epoch+1:02d}/{args.epochs} | loss={train_loss:.4f} | val_acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc, best_state, stale = val_acc, {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}, 0
        else:
            stale += 1
        if stale >= patience:
            print("Early stopping."); break

    if best_state is not None: model.load_state_dict(best_state)
    weights_path = MODEL_DIR / "mobilenetv4_snake.pth"
    torch.save(model.cpu().state_dict(), weights_path)
    (MODEL_DIR / "class_labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    (MODEL_DIR / "model_config.json").write_text(json.dumps({
        "architecture": MODEL_NAME, "image_size": config.get("input_size", [3,256,256])[-1],
        "classes": len(labels), "labels": labels, "validation_accuracy": best_acc
    }, indent=2), encoding="utf-8")

    # Final report on held-out validation images only; singleton classes are not represented.
    model.to(device).eval(); ys, ps = [], []
    with torch.inference_mode():
        for x, y in val_loader:
            ps.extend(model(x.to(device)).argmax(1).cpu().tolist()); ys.extend(y.tolist())
    if ys:
        report = classification_report(ys, ps, labels=list(range(len(labels))),
            target_names=labels, output_dict=True, zero_division=0)
        (REPORT_DIR / "validation_metrics.json").write_text(json.dumps({
            "validation_accuracy": accuracy_score(ys, ps),
            "macro_f1": report["macro avg"]["f1-score"],
            "weighted_f1": report["weighted avg"]["f1-score"],
            "validation_images": len(ys),
            "warning": "Validation only, not an independent final test. Single-image classes have no held-out validation example."
        }, indent=2), encoding="utf-8")
        np.savetxt(REPORT_DIR / "confusion_matrix.csv",
                   confusion_matrix(ys, ps, labels=list(range(len(labels)))), delimiter=",", fmt="%d")
        with (REPORT_DIR / "classification_report.csv").open("w", newline="", encoding="utf-8") as f:
            w=csv.writer(f); w.writerow(["species","precision","recall","f1-score","support"])
            for name in labels:
                r=report[name]; w.writerow([name,r["precision"],r["recall"],r["f1-score"],r["support"]])
    print(f"Saved: {weights_path}")
    print(f"Best validation accuracy: {best_acc:.2%}")
    print("Do not report this as final test accuracy. Collect more verified images and evaluate on an independent test set.")

if __name__ == "__main__": main()
