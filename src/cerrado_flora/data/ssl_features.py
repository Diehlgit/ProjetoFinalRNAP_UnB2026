"""Características de um modelo auto-supervisionado pré-treinado (DINOv2), congelado.

Usado só como extrator, para formar os grupos morfológicos (`morph_groups`); nada é
treinado. DINOv2: código e pesos sob licença Apache-2.0 (github.com/facebookresearch/dinov2),
carregados por `torch.hub`. O pré-processamento é o de avaliação do projeto (lado menor 256
+ recorte central 224, normalização ImageNet, a mesma usada pelo DINOv2); 224 = 16 × 14.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cerrado_flora.data.download import sha256_file
from cerrado_flora.training.data import ManifestDataset, build_transforms, load_split

HUB_REPO = "facebookresearch/dinov2"


def load_dinov2(variant: str, device: torch.device) -> tuple[torch.nn.Module, dict]:
    """Modelo em modo de avaliação e metadados (variante e SHA-256 dos pesos baixados)."""
    model = torch.hub.load(HUB_REPO, variant).to(device).eval()
    ckpt_dir = Path(torch.hub.get_dir()) / "checkpoints"
    weights = sorted(ckpt_dir.glob(f"{variant}_pretrain*.pth"))
    meta = {"hub_repo": HUB_REPO, "variant": variant,
            "weights_file": weights[0].name if weights else None,
            "weights_sha256": sha256_file(weights[0]) if weights else None}
    return model, meta


@torch.no_grad()
def extract_features(model: torch.nn.Module, manifest: str | Path, root: str | Path,
                     split: str, data_cfg: dict, device: torch.device,
                     batch_size: int = 64, num_workers: int = 2) -> dict[str, np.ndarray]:
    """Token CLS (após a normalização final) de cada foto da divisão, na ordem do manifesto."""
    ds = ManifestDataset(load_split(manifest, split), root, build_transforms(data_cfg, False))
    loader = DataLoader(ds, batch_size=batch_size, num_workers=num_workers)
    feats = [model(x.to(device)).float().cpu() for x, _ in loader]
    return {"features": torch.cat(feats).numpy(), "labels": ds.labels,
            "photo_ids": ds.photo_ids, "observation_ids": ds.observation_ids}
