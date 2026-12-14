"""One-class PatchCore on rotation-aligned original RGB coins (Anomalib 2.0.0)."""
import argparse
import csv
import json
import random
import sys
from pathlib import Path
import numpy as np
from PIL import Image

FAMILIES = ("dataset_public_manufacturing_defects", "dataset_public_circulation_quality")
SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--dataset-root", type=Path)
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--coreset-device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threshold", type=float)
    p.add_argument("--output-dir", type=Path)
    a = p.parse_args()
    repo = a.repo_root.resolve()
    root = (a.dataset_root or repo).resolve()
    out = (a.output_dir or repo / "PatchCore/results/rotated_rgb").resolve()
    sys.path.insert(0, str(repo / "JEPA/experiments"))
    from preprocess_coins import REFERENCE_COINS, descriptor, get_angle, image_id
    train = []
    for family in FAMILIES:
        folder = root / family / "train/good"
        if not folder.is_dir():
            raise FileNotFoundError(f"{folder} (pass --dataset-root with parent of both dataset folders)")
        train.extend(dict(image_id=x.relative_to(root).as_posix(), label=0, category="good")
                     for x in sorted(folder.rglob("*")) if x.is_file() and x.suffix.lower() in SUFFIXES)
    with (repo / "processed_data/supervised_5fold.csv").open(newline="", encoding="utf-8-sig") as f:
        val = [dict(image_id=image_id(r["path"]), label=int(r["label"]), category=r["category"])
               for r in csv.DictReader(f)]
    if (len(train), len(val)) != (4243, 880):
        raise ValueError(f"Unexpected split counts: {len(train)}, {len(val)}")
    ids = [r["image_id"] for r in train + val]
    if len(ids) != len(set(ids)) or {r["label"] for r in val} != {0, 1}:
        raise ValueError("Duplicate IDs or invalid validation labels")
    for r in val:
        x = Path(r["image_id"])
        if x.parts[0] not in FAMILIES or x.parts[1:3] != ("test", "bad" if r["label"] else "good"):
            raise ValueError(f"Invalid validation path: {x}")
        if not (root / x).is_file():
            raise FileNotFoundError(root / x)
    print(f"Training: {len(train)} good; validation: {len(val)}", flush=True)
    import torch
    from torch.utils.data import Dataset, DataLoader
    from torchvision.transforms import Compose, Resize, ToTensor, Normalize
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel
    from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                                 roc_auc_score, f1_score, ConfusionMatrixDisplay)
    from matplotlib import pyplot as plt
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    coreset_device = a.coreset_device if a.coreset_device != "auto" else ("cuda" if device == "cuda" else "cpu")
    print(f"Feature extraction: {device}; coreset: {coreset_device}", flush=True)
    templates = []
    train_ids = {r["image_id"] for r in train}
    for filename, angle in REFERENCE_COINS:
        identity = f"{FAMILIES[0]}/train/good/{filename}"
        if identity not in train_ids:
            raise ValueError("Rotation reference is outside training split")
        with Image.open(root / identity) as image:
            ref = image.convert("RGB").rotate(angle, resample=Image.Resampling.BICUBIC)
            templates.append(descriptor(ref)[0])
    transform = Compose([Resize((128, 128)), ToTensor(),
                         Normalize([.485, .456, .406], [.229, .224, .225])])
    class Coins(Dataset):
        def __init__(self, rows): self.rows = rows
        def __len__(self): return len(self.rows)
        def __getitem__(self, i):
            with Image.open(root / self.rows[i]["image_id"]) as image:
                rgb = image.convert("RGB")
                features, center = descriptor(rgb)
                fits = [get_angle(features, t) for t in templates]
                face = int(np.argmax([score for _, score in fits]))
                angle = fits[face][0]
                rgb = rgb.rotate(angle, resample=Image.Resampling.BICUBIC,
                                 center=center, expand=False, fillcolor=(0,0,0))
            return transform(rgb), angle, face
    def loader(rows):
        return DataLoader(Coins(rows), batch_size=a.batch_size, shuffle=False, num_workers=0)
    model = PatchcoreModel(backbone="resnet18", layers=("layer2","layer3"),
                           pre_trained=True, num_neighbors=9).to(device)
    model.requires_grad_(False)
    model.train()
    model.feature_extractor.eval()
    bank, offset = None, 0
    with torch.no_grad():
        for i, (x, _, _) in enumerate(loader(train)):
            emb = model(x.to(device)).detach().cpu()
            if bank is None:
                bank = torch.empty((len(train)*(len(emb)//len(x)), emb.shape[1]), dtype=emb.dtype)
            bank[offset:offset+len(emb)] = emb
            offset += len(emb)
            if i % 25 == 0 or offset == len(bank):
                print(f"Extracted {min((i+1)*a.batch_size,len(train))}/{len(train)}", flush=True)
        assert bank is not None and offset == len(bank)
        print(f"Selecting 0.1% coreset from {len(bank):,} patches", flush=True)
        model.to(coreset_device)
        bank = bank.to(coreset_device)
        model.subsample_embedding(embedding=bank, sampling_ratio=.001)
        del bank
        model.to(device).eval()
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.memory_bank.detach().cpu(), out / "memory_bank.pt")
    scores, rotations, faces = [], [], []
    with torch.no_grad():
        for i, (x, angle, face) in enumerate(loader(val)):
            scores.extend(model(x.to(device)).pred_score.detach().cpu().reshape(-1).tolist())
            rotations.extend(angle.tolist())
            faces.extend(face.tolist())
            if i % 25 == 0:
                print(f"Scored {min((i+1)*a.batch_size,len(val))}/{len(val)}", flush=True)
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray([r["label"] for r in val])
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid scores")
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    threshold = float(thresholds[int(np.argmax(f))]) if a.threshold is None else a.threshold
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels,pred,labels=[0,1]).ravel().tolist()
    result = dict(auroc=float(roc_auc_score(labels,scores)), average_precision=float(average_precision_score(labels,scores)),
                  threshold=threshold, threshold_selection="best_f1_on_validation" if a.threshold is None else "user_supplied",
                  f1=float(f1_score(labels,pred)), accuracy=(tn+tp)/len(labels),
                  recall=tp/(tp+fn), false_positive_rate=fp/(fp+tn), confusion_matrix=[[tn,fp],[fn,tp]],
                  train_count=len(train), validation_count=len(val), seed=a.seed, backbone="resnet18",
                  layers=["layer2","layer3"], image_size=128, coreset_sampling_ratio=.001,
                  coreset_patches=len(model.memory_bank), preprocessing="RGB_rotation_only_plus_model_resize_normalization",
                  validation_good=int((labels==0).sum()), validation_defective=int((labels==1).sum()),
                  final_test_evaluated=False, cross_validation=False)
    with (out / "predictions.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id","category","actual","predicted","anomaly_score","rotation_ccw_degrees","face"])
        for r,s,yhat,angle,face in zip(val,scores,pred,rotations,faces):
            writer.writerow([r["image_id"],r["category"],r["label"],yhat,s,angle,["building","number"][face]])
    (out / "results.json").write_text(json.dumps(result,indent=2)+"\n")
    fig,ax = plt.subplots(figsize=(5,4))
    ConfusionMatrixDisplay(np.array(result["confusion_matrix"]),display_labels=["Good","Defective"]).plot(ax=ax,colorbar=False)
    ax.set_title(f'PatchCore: rotated RGB\nAUROC {result["auroc"]:.3f} | F1 {result["f1"]:.3f}')
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png",dpi=180)
    plt.close(fig)
    print(json.dumps(result,indent=2),flush=True)
    print(f"Results saved to {out}",flush=True)

if __name__ == "__main__":
    main()
