import argparse
import time
from data.prepare_ham10000 import prepare_data
from centralized.train_centralized import run_centralized
from federated.train_federated import run_federated
from evaluate import generate_comparison_report


def main():
    parser = argparse.ArgumentParser(description="High-Accuracy Federated Medical Diagnosis Pipeline (v3)")
    parser.add_argument("--local-raw", action="store_true", help="Use local HAM10000 CSV/images instead of Hugging Face streaming")
    parser.add_argument("--rounds", type=int, default=20, help="Number of federated rounds / centralized epochs")
    args = parser.parse_args()

    t0 = time.time()
    print("=== Step 1: Preparing Non-IID Hospital Silos & Extracting Dermoscopy Swin Embeddings ===")
    prepare_data(use_local_raw=args.local_raw)

    print("\n=== Step 2: Training Centralized Baseline ===")
    run_centralized(epochs=args.rounds)

    print("\n=== Step 3: Training Federated Averaging (FedAvg + DP) ===")
    run_federated(rounds=args.rounds, local_epochs=4, algo="fedavg", dp_sigma=0.003)

    print("\n=== Step 4: Training Federated Proximal (FedProx + DP) ===")
    run_federated(rounds=args.rounds, local_epochs=4, algo="fedprox", dp_sigma=0.003)

    print("\n=== Step 5: Generating Comparative Evaluation Metrics, Curve & Confusion Matrix ===")
    generate_comparison_report()

    print(f"\n[DONE] Complete pipeline finished in {time.time() - t0:.1f} seconds!")


if __name__ == "__main__":
    main()
