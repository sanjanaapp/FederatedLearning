import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModelForImageClassification

PRETRAINED_CKPT = "Anwarkh1/Skin_Cancer-Image_Classification"


class DermoscopySwinExtractor(nn.Module):
    """Dermoscopy-pretrained Vision Transformer backbone returning pooled hidden embeddings."""
    def __init__(self, model_name=PRETRAINED_CKPT):
        super().__init__()
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        full_model = AutoModelForImageClassification.from_pretrained(model_name)
        # Dynamically grab the underlying encoder (vit, swin, etc.)
        self.encoder = getattr(full_model, full_model.base_model_prefix)
        self.feature_dim = full_model.config.hidden_size

    def forward(self, pixel_values):
        outputs = self.encoder(pixel_values=pixel_values)
        if getattr(outputs, "pooler_output", None) is not None:
            return outputs.pooler_output
        # Fallback to CLS token / mean pooling if pooler_output is None
        return outputs.last_hidden_state[:, 0]


class FederatedDiagnosisHead(nn.Module):
    """Residual MLP classifier head trained across federated hospital nodes."""
    def __init__(self, in_features=768, num_classes=7):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, features):
        h = self.input_proj(features)
        return self.classifier(h)


class FullSwinDiagnosisModel(nn.Module):
    """End-to-end model combining dermoscopy ViT backbone + federated classifier head."""
    def __init__(self, model_name=PRETRAINED_CKPT, num_classes=7):
        super().__init__()
        self.extractor = DermoscopySwinExtractor(model_name=model_name)
        self.head = FederatedDiagnosisHead(
            in_features=self.extractor.feature_dim, num_classes=num_classes
        )

    def forward(self, pixel_values):
        # Multi-view Test-Time Augmentation (original + horizontal flip)
        f1 = self.extractor(pixel_values)
        f2 = self.extractor(torch.flip(pixel_values, dims=[3]))
        feats = 0.5 * (f1 + f2)
        return self.head(feats)