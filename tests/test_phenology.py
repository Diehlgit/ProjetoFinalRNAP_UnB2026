"""Prior fenológico (sem PyTorch)."""

import numpy as np
import pandas as pd
import pytest

from cerrado_flora.evaluation.phenology import apply_prior, month_prior, months_of, train_prior


def test_months_of():
    assert months_of(["2023-01-31", "2024-12-01"]).tolist() == [1, 12]


def test_prior_rows_sum_to_one_and_smoothing():
    p = month_prior([0, 0, 0, 1], [3, 3, 4, 7], n_classes=3)
    assert np.allclose(p.sum(axis=1), 1)
    assert p[0, 2] == pytest.approx((2 + 1) / (3 + 12))   # março, espécie 0
    assert p[0, 0] == pytest.approx(1 / 15)                # mês sem observações: > 0
    assert np.allclose(p[2], 1 / 12)                       # espécie sem observações: uniforme


def test_prior_rejects_invalid_month():
    with pytest.raises(ValueError):
        month_prior([0], [13], 1)


def test_uniform_prior_changes_nothing():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    out = apply_prior(probs, [1, 5], np.full((3, 12), 1 / 12))
    assert np.allclose(out, probs)


def test_apply_prior_hand_example():
    probs = np.array([[0.5, 0.5]])
    prior = np.full((2, 12), 0.05)
    prior[0, 7] = 0.3  # espécie 0 frequente em agosto
    out = apply_prior(probs, [8], prior)
    assert np.allclose(out, [[0.3 / 0.35, 0.05 / 0.35]])
    assert np.allclose(apply_prior(probs, [1], prior), [[0.5, 0.5]])


def test_train_prior_uses_train_observations_once():
    images = pd.DataFrame({
        "split": ["train", "train", "train", "val"],
        "observation_id": [1, 1, 2, 3],          # observação 1 tem duas fotos
        "class_index": [0, 0, 0, 0],
        "observed_on": ["2020-02-10", "2020-02-10", "2021-02-03", "2022-09-09"],
    })
    p = train_prior(images, n_classes=1)
    assert p[0, 1] == pytest.approx((2 + 1) / (2 + 12))  # 2 observações em fevereiro
    assert p[0, 8] == pytest.approx(1 / 14)              # setembro só na validação: ignorado
