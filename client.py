import copy
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


class HospitalClient:
    """Isolated hospital node performing local training + Differential Privacy noise injection."""
    def __init__(self, client_id, features_path, class_weights=None, device="cpu"):
        self.client_id = client_id
        self.device = device
        data = torch.load(features_path, map_location="cpu")
        self.dataset = TensorDataset(data["features"], data["labels"])
        self.loader = DataLoader(self.dataset, batch_size=64, shuffle=True)
        self.class_weights = class_weights.to(device) if class_weights is not None else None

    def train(self, global_head, epochs=4, lr=1e-3, algo="fedprox", mu=0.03, dp_sigma=0.003, clip_norm=1.0):
        local_model = copy.deepcopy(global_head).to(self.device)
        global_weights = {k: v.detach().clone() for k, v in global_head.state_dict().items()}
        optimizer = torch.optim.AdamW(local_model.parameters(), lr=lr, weight_decay=1e-3)
        criterion = nn.CrossEntropyLoss(weight=self.class_weights, label_smoothing=0.05)

        local_model.train()
        for _ in range(epochs):
            for feats, labels in self.loader:
                feats, labels = feats.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = local_model(feats)
                loss = criterion(outputs, labels)

                # FedProx proximal penalty to prevent Non-IID client drift
                if algo == "fedprox":
                    prox_term = 0.0
                    for name, param in local_model.named_parameters():
                        prox_term += ((param - global_weights[name].to(self.device)) ** 2).sum()
                    loss += (mu / 2.0) * prox_term

                loss.backward()
                torch.nn.utils.clip_grad_norm_(local_model.parameters(), clip_norm)
                optimizer.step()

        # Differential Privacy: add calibrated Gaussian noise to weight updates
        noisy_state = {}
        with torch.no_grad():
            for k, v in local_model.state_dict().items():
                delta = v.cpu() - global_weights[k].cpu()
                if dp_sigma > 0 and delta.dtype.is_floating_point:
                    noise = torch.randn_like(delta) * dp_sigma
                    delta = delta + noise
                noisy_state[k] = global_weights[k].cpu() + delta

        return noisy_state, len(self.dataset)
