import os
import json
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, balanced_accuracy_score
from models.swin_dermoscopy import FederatedDiagnosisHead
from federated.client import HospitalClient
from federated.server import federated_aggregate


def evaluate_head(head, test_loader, device):
    head.eval()
    correct, total = 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            preds = head(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(y.cpu().tolist())
    acc = correct / total
    bal_acc = balanced_accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return acc, bal_acc, macro_f1


def run_federated(rounds=20, local_epochs=4, algo="fedprox", dp_sigma=0.003):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test_data = torch.load("data/splits/global_test_features.pt", map_location="cpu")
    in_features = test_data["features"].shape[1]
    test_loader = DataLoader(
        TensorDataset(test_data["features"], test_data["labels"]), batch_size=128
    )

    weights_path = "data/splits/class_weights.pt"
    class_weights = torch.load(weights_path) if os.path.exists(weights_path) else None

    clients = [
        HospitalClient(i + 1, f"data/splits/hospital_{i+1}_features.pt", class_weights, device)
        for i in range(3)
    ]

    torch.manual_seed(42)
    global_head = FederatedDiagnosisHead(in_features=in_features, num_classes=7).to(device)
    history = []

    for r in range(1, rounds + 1):
        lr = 1e-3 * (0.95 ** (r - 1))
        updates = [
            c.train(global_head, epochs=local_epochs, lr=lr, algo=algo, dp_sigma=dp_sigma)
            for c in clients
        ]
        global_head = federated_aggregate(global_head, updates)
        acc, bal_acc, macro_f1 = evaluate_head(global_head, test_loader, device)
        history.append({
            "round": r,
            "accuracy": round(acc * 100, 2),
            "balanced_accuracy": round(bal_acc * 100, 2),
            "macro_f1": round(macro_f1 * 100, 2)
        })
        print(f"[{algo.upper()}] Round {r:02d}/{rounds} | Acc: {acc*100:.2f}% | Bal-Acc: {bal_acc*100:.2f}% | Macro-F1: {macro_f1*100:.2f}%")

    os.makedirs("artifacts", exist_ok=True)
    torch.save(global_head.state_dict(), f"artifacts/head_{algo}.pth")
    with open(f"artifacts/history_{algo}.json", "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    run_federated(rounds=20, local_epochs=4, algo="fedavg", dp_sigma=0.003)
    run_federated(rounds=20, local_epochs=4, algo="fedprox", dp_sigma=0.003)
