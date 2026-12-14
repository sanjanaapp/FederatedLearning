import os
import gc
import argparse
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from models.swin_dermoscopy import DermoscopySwinExtractor, PRETRAINED_CKPT

LABEL_MAP = {
    'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3, 'mel': 4, 'nv': 5, 'vasc': 6,
    'actinic_keratoses': 0,
    'basal_cell_carcinoma': 1,
    'benign_keratosis-like_lesions': 2,
    'dermatofibroma': 3,
    'melanoma': 4,
    'melanocytic_nevi': 5,
    'vascular_lesions': 6,
}


def map_dx_to_label(dx_val):
    if isinstance(dx_val, int):
        return dx_val
    key = str(dx_val).strip().lower().replace(" ", "_")
    if key in LABEL_MAP:
        return LABEL_MAP[key]
    raise ValueError(f"Unknown label value: {dx_val}")


class DualViewDermoscopyDataset(Dataset):
    """Prepares original + horizontally flipped tensors using the Swin image processor."""
    def __init__(self, items, processor, is_hf=True, img_dir=None):
        self.items = items
        self.processor = processor
        self.is_hf = is_hf
        self.img_dir = img_dir

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        if self.is_hf:
            row = self.items[idx]
            img = row["image"].convert("RGB")
            label = map_dx_to_label(row["dx"])
        else:
            row = self.items.iloc[idx]
            path = os.path.join(self.img_dir, f"{row['image_id']}.jpg")
            img = Image.open(path).convert("RGB")
            label = int(row["label"])

        t1 = self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
        t2 = torch.flip(t1, dims=[2])
        return t1, t2, label


def extract_dual_view_embeddings(dataset, extractor, device, batch_size=4, augment_train=True):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    n_samples = len(dataset) * (2 if augment_train else 1)
    feat_dim = extractor.feature_dim
    all_feats = torch.empty((n_samples, feat_dim), dtype=torch.float32)
    all_labels = torch.empty((n_samples,), dtype=torch.long)

    extractor.eval()
    total_batches = len(loader)
    ptr = 0
    with torch.inference_mode():
        for b_idx, (t1, t2, labels) in enumerate(loader, 1):
            bsz = labels.size(0)
            f1 = extractor(t1.to(device)).cpu()
            f2 = extractor(t2.to(device)).cpu()
            if augment_train:
                all_feats[ptr : ptr + bsz] = f1
                all_labels[ptr : ptr + bsz] = labels
                ptr += bsz
                all_feats[ptr : ptr + bsz] = f2
                all_labels[ptr : ptr + bsz] = labels
                ptr += bsz
            else:
                all_feats[ptr : ptr + bsz] = 0.5 * (f1 + f2)
                all_labels[ptr : ptr + bsz] = labels
                ptr += bsz
            del t1, t2, f1, f2
            if b_idx % 50 == 0 or b_idx == total_batches:
                gc.collect()
                print(f"   Batch {b_idx}/{total_batches} processed...", flush=True)
    return all_feats, all_labels


def compute_class_weights(labels_tensor, num_classes=7):
    counts = torch.bincount(labels_tensor, minlength=num_classes).float()
    counts = torch.clamp(counts, min=1.0)
    weights = (counts.sum() / counts) ** 0.30
    return weights / weights.mean()


def prepare_data(use_local_raw=False,
                 metadata_csv="data/raw/HAM10000_metadata.csv",
                 img_dir="data/raw/images",
                 output_dir="data/splits",
                 num_clients=3,
                 alpha=0.5):
    os.makedirs(output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[INFO] Loading dermoscopy-pretrained Swin backbone ({PRETRAINED_CKPT}) on {device}...")
    extractor = DermoscopySwinExtractor(PRETRAINED_CKPT).to(device)

    if use_local_raw:
        if not os.path.exists(metadata_csv):
            raise FileNotFoundError(f"Local metadata not found at {metadata_csv}")
        df = pd.read_csv(metadata_csv)
        df["label"] = df["dx"].apply(map_dx_to_label)
        train_df, test_df = train_test_split(df, test_size=0.15, stratify=df["label"], random_state=42)

        np.random.seed(42)
        client_indices = [[] for _ in range(num_clients)]
        for c in range(7):
            idx = train_df[train_df["label"] == c].index.to_numpy()
            np.random.shuffle(idx)
            proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
            splits = (np.cumsum(proportions) * len(idx)).astype(int)[:-1]
            for client_id, split in enumerate(np.split(idx, splits)):
                client_indices[client_id].extend(split)

        all_train_labels = []
        for i, indices in enumerate(client_indices):
            out_path = os.path.join(output_dir, f"hospital_{i+1}_features.pt")
            if os.path.exists(out_path):
                cached = torch.load(out_path, map_location="cpu")
                all_train_labels.append(cached["labels"])
                print(f"Hospital {i+1}: Already cached ({len(cached['labels'])} embeddings) — skipping!")
                continue

            client_df = train_df.loc[indices].sample(frac=1, random_state=42).reset_index(drop=True)
            ds = DualViewDermoscopyDataset(client_df, extractor.processor, is_hf=False, img_dir=img_dir)
            feats, labels = extract_dual_view_embeddings(ds, extractor, device, batch_size=4, augment_train=True)
            all_train_labels.append(labels)
            torch.save({"features": feats, "labels": labels}, out_path)
            print(f"Hospital {i+1}: {len(client_df)} images -> {len(labels)} dual-view embeddings cached.")
            del feats
            gc.collect()

        test_out_path = os.path.join(output_dir, "global_test_features.pt")
        if os.path.exists(test_out_path):
            cached_test = torch.load(test_out_path, map_location="cpu")
            test_labels = cached_test["labels"]
            print(f"Global Held-Out Test Set: Already cached ({len(test_labels)} samples) — skipping!")
        else:
            test_ds = DualViewDermoscopyDataset(test_df.reset_index(drop=True), extractor.processor, is_hf=False, img_dir=img_dir)
            test_feats, test_labels = extract_dual_view_embeddings(test_ds, extractor, device, batch_size=4, augment_train=False)
            torch.save({"features": test_feats, "labels": test_labels}, test_out_path)
            print(f"Global Held-Out Test Set: {len(test_labels)} samples cached.")
            del test_feats
            gc.collect()

        weights = compute_class_weights(torch.cat(all_train_labels))
        torch.save(weights, os.path.join(output_dir, "class_weights.pt"))
        return

    from datasets import load_dataset
    print("[INFO] Loading cached HAM10000 from Hugging Face ('marmal88/skin_cancer')...")
    hf_ds = load_dataset("marmal88/skin_cancer")
    train_split = hf_ds["train"]
    test_split = hf_ds["test"] if "test" in hf_ds else hf_ds["validation"]

    np.random.seed(42)
    labels_arr = np.array([map_dx_to_label(dx) for dx in train_split["dx"]])
    client_indices = [[] for _ in range(num_clients)]
    for c in range(7):
        idx = np.where(labels_arr == c)[0]
        np.random.shuffle(idx)
        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
        splits = (np.cumsum(proportions) * len(idx)).astype(int)[:-1]
        for client_id, split in enumerate(np.split(idx, splits)):
            client_indices[client_id].extend(split.tolist())

    all_train_labels = []
    for i, indices in enumerate(client_indices):
        out_path = os.path.join(output_dir, f"hospital_{i+1}_features.pt")
        if os.path.exists(out_path):
            cached = torch.load(out_path, map_location="cpu")
            all_train_labels.append(cached["labels"])
            print(f"Hospital {i+1}: Already cached ({len(cached['labels'])} embeddings) — skipping!")
            continue

        np.random.shuffle(indices)
        sub_ds = train_split.select(indices)
        ds = DualViewDermoscopyDataset(sub_ds, extractor.processor, is_hf=True)
        feats, labels = extract_dual_view_embeddings(ds, extractor, device, batch_size=4, augment_train=True)
        all_train_labels.append(labels)
        torch.save({"features": feats, "labels": labels}, out_path)
        print(f"Hospital {i+1}: {len(indices)} images -> {len(labels)} dual-view embeddings cached.")
        del feats
        gc.collect()

    test_out_path = os.path.join(output_dir, "global_test_features.pt")
    if os.path.exists(test_out_path):
        cached_test = torch.load(test_out_path, map_location="cpu")
        test_labels = cached_test["labels"]
        print(f"Global Held-Out Test Set: Already cached ({len(test_labels)} samples) — skipping!")
    else:
        test_ds = DualViewDermoscopyDataset(test_split, extractor.processor, is_hf=True)
        test_feats, test_labels = extract_dual_view_embeddings(test_ds, extractor, device, batch_size=4, augment_train=False)
        torch.save({"features": test_feats, "labels": test_labels}, test_out_path)
        print(f"Global Held-Out Test Set: {len(test_labels)} samples cached.")
        del test_feats
        gc.collect()

    weights = compute_class_weights(torch.cat(all_train_labels))
    torch.save(weights, os.path.join(output_dir, "class_weights.pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-raw", action="store_true", help="Use local HAM10000 CSV/images instead of Hugging Face")
    args = parser.parse_args()
    prepare_data(use_local_raw=args.local_raw)