import json
import os
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from models.swin_dermoscopy import FederatedDiagnosisHead

CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']


def generate_comparison_report():
    os.makedirs("artifacts", exist_ok=True)
    models = {
        "Centralized (Baseline)": "artifacts/history_centralized.json",
        "FedAvg + DP (σ=0.003)": "artifacts/history_fedavg.json",
        "FedProx + DP (σ=0.003)": "artifacts/history_fedprox.json",
    }

    plt.figure(figsize=(8, 5))
    summary = {}

    for label, path in models.items():
        if not os.path.exists(path):
            continue
        with open(path) as f:
            hist = json.load(f)
        rounds = [h["round"] for h in hist]
        accs = [h["accuracy"] for h in hist]
        bal_accs = [h.get("balanced_accuracy", 0) for h in hist]
        f1s = [h["macro_f1"] for h in hist]
        plt.plot(rounds, accs, marker="o", linewidth=2, label=label)
        summary[label] = {
            "final_accuracy": accs[-1],
            "best_accuracy": max(accs),
            "final_balanced_accuracy": bal_accs[-1],
            "final_macro_f1": f1s[-1],
        }

    plt.title("Centralized vs. Privacy-Preserving Federated Learning (HAM10000)")
    plt.xlabel("Communication Round / Epoch")
    plt.ylabel("Global Held-Out Test Accuracy (%)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("artifacts/comparison_curve.png", dpi=200)
    plt.close()

    test_path = "data/splits/global_test_features.pt"
    head_path = "artifacts/head_fedprox.pth"
    if os.path.exists(test_path) and os.path.exists(head_path):
        test_data = torch.load(test_path, map_location="cpu")
        head = FederatedDiagnosisHead(in_features=test_data["features"].shape[1], num_classes=7)
        head.load_state_dict(torch.load(head_path, map_location="cpu"))
        head.eval()
        with torch.no_grad():
            preds = head(test_data["features"]).argmax(dim=1).numpy()
        cm = confusion_matrix(test_data["labels"].numpy(), preds)

        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        ax.imshow(cm, cmap="Greys")
        ax.set_xticks(range(7))
        ax.set_yticks(range(7))
        ax.set_xticklabels(CLASS_NAMES)
        ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")
        ax.set_title("FedProx Global Model Confusion Matrix (Held-Out Test Set)")
        for i in range(7):
            for j in range(7):
                color = "white" if cm[i, j] > cm.max() * 0.5 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=9)
        plt.tight_layout()
        plt.savefig("artifacts/confusion_matrix_fedprox.png", dpi=200)
        plt.close()

    with open("artifacts/evaluation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Comparative Evaluation Summary (Held-Out Test Set) ===")
    for k, v in summary.items():
        print(f"{k:26s} -> Acc: {v['final_accuracy']:.2f}% (Best: {v['best_accuracy']:.2f}%) | Bal-Acc: {v['final_balanced_accuracy']:.2f}% | Macro-F1: {v['final_macro_f1']:.2f}%")


if __name__ == "__main__":
    generate_comparison_report()
