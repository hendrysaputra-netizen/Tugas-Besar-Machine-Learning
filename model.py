"""Model PyTorch: standarisasi -> proyeksi (PCA/LDA/identitas) -> Logistic Regression (softmax).

Satu objek WinePipeline membungkus seluruh pipeline Part 2, sehingga checkpoint .pth
berdiri sendiri: input berupa 13 fitur mentah, keluaran berupa logit tiga kelas.
"""
import torch
import torch.nn as nn


class WinePipeline(nn.Module):
    def __init__(self, n_features: int = 13, k: int = 2, n_classes: int = 3):
        super().__init__()
        # buffer = parameter tetap hasil fit (tidak dilatih lewat optimizer)
        self.register_buffer("scale_mean", torch.zeros(n_features))
        self.register_buffer("scale_std", torch.ones(n_features))
        self.register_buffer("proj_mean", torch.zeros(n_features))
        self.register_buffer("proj_matrix", torch.eye(n_features, k))
        self.linear = nn.Linear(k, n_classes)   # Logistic Regression multikelas

    def embed(self, x):
        """Fitur mentah -> ruang hasil reduksi dimensi (k dimensi)."""
        xs = (x - self.scale_mean) / self.scale_std
        return (xs - self.proj_mean) @ self.proj_matrix

    def forward(self, x):
        return self.linear(self.embed(x))


def build_from_state(k: int, state_dict) -> WinePipeline:
    model = WinePipeline(k=k)
    model.load_state_dict(state_dict)
    return model.eval()
