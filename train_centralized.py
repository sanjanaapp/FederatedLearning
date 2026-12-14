import os
import json
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from models.swin_dermoscopy import FederatedDiagnosisHead
from federated.train_federated import evaluate_head


def run_centralized(epochs=20):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    feats_list, labels_list = [], []
    for i in range(3):
        d = torch.load(f"data/splits/hospital_{i+1}_features.pt", map_location="cpu")
        feats_list.append(d["features"])
        labels_list.append(d["labels"])

    all_feats = torch.cat(feats_list, dim=0)
    in_features = all_feats.shape[1]
    train_ds = TensorDataset(all_feats, torch.cat(labels_list, dim=0))
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    test_data = torch.load("data/splits/global_test_features.pt", map_location="cpu")
    test_loader = DataLoader(
        TensorDataset(test_data["features"], test_data["labels"]), batch_size=128
    )

    weights_path = "data/splits/class_weights.pt"
    class_weights = torch.load(weights_path).to(device) if os.path.exists(weights_path) else None

    torch.manual_seed(42)
    head = FederatedDiagnosisHead(in_features=in_features, num_classes=7).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    history = []

    for ep in range(1, epochs + 1):
        head.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(head(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        acc, bal_acc, macro_f1 = evaluate_head(head, test_loader, device)
        history.append({
            "round": ep,
            "accuracy": round(acc * 100, 2),
            "balanced_accuracy": round(bal_acc * 100, 2),
            "macro_f1": round(macro_f1 * 100, 2)
        })
        print(f"[CENTRALIZED] Epoch {ep:02d}/{epochs} | Acc: {acc*100:.2f}% | Bal-Acc: {bal_acc*100:.2f}% | Macro-F1: {macro_f1*100:.2f}%")

    os.makedirs("artifacts", exist_ok=True)
    torch.save(head.state_dict(), "artifacts/head_centralized.pth")
    with open("artifacts/history_centralized.json", "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    run_centralized(epochs=20)
