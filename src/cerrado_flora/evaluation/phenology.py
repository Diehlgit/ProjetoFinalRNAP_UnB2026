"""Prior fenológico: combina as predições do modelo com o mês da observação.

Protocolo (docs/decisoes.md, 2026-11-30), fixado antes da execução e sem ajuste:
- prior P(mês | espécie) contado nas observações de **treino** (uma contagem por
  observação, mês de `observed_on`), com suavização +1 em cada mês:
  (n_espécie,mês + 1) / (n_espécie + 12);
- combinação, supondo foto e mês independentes dada a espécie:
  P(espécie | foto, mês) ∝ P(espécie | foto) · P(mês | espécie), normalizada.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def months_of(dates) -> np.ndarray:
    """Mês (1–12) de datas no formato AAAA-MM-DD."""
    m = pd.to_datetime(pd.Series(dates), format="%Y-%m-%d", errors="raise").dt.month
    return m.to_numpy(dtype=np.int64)


def month_prior(labels, months, n_classes: int, alpha: float = 1.0) -> np.ndarray:
    """Matriz (n_classes, 12) com P(mês | espécie); uma linha por espécie, somando 1."""
    labels, months = np.asarray(labels), np.asarray(months)
    if months.min() < 1 or months.max() > 12:
        raise ValueError("meses devem estar entre 1 e 12")
    counts = np.zeros((n_classes, 12))
    np.add.at(counts, (labels, months - 1), 1)
    return (counts + alpha) / (counts.sum(axis=1, keepdims=True) + 12 * alpha)


def train_prior(images: pd.DataFrame, n_classes: int, alpha: float = 1.0) -> np.ndarray:
    """Prior a partir do manifesto: só a divisão de treino, uma contagem por observação."""
    obs = images[images["split"] == "train"].drop_duplicates("observation_id")
    return month_prior(obs["class_index"].to_numpy(), months_of(obs["observed_on"]),
                       n_classes, alpha)


def apply_prior(probs: np.ndarray, months, prior: np.ndarray) -> np.ndarray:
    """P(espécie | foto, mês), normalizada por linha."""
    post = np.asarray(probs, dtype=np.float64) * prior[:, np.asarray(months) - 1].T
    return post / post.sum(axis=1, keepdims=True)
