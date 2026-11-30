"""Perda por grupo morfológico (exige PyTorch; roda no Colab)."""

import math

import pytest

torch = pytest.importorskip("torch")

from cerrado_flora.training.losses import GroupCrossEntropy

GROUPS = [0, 0, 0, 1, 1, 2]  # classe 5 sozinha no grupo 2


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(8, 6, generator=g), torch.tensor([0, 1, 2, 3, 4, 5, 0, 3])


def test_lambda_zero_equals_cross_entropy():
    logits, y = _batch()
    ref = torch.nn.functional.cross_entropy(logits, y, label_smoothing=0.1)
    assert torch.allclose(GroupCrossEntropy(GROUPS, 0.0, 0.1)(logits, y), ref)


def test_singleton_group_contributes_nothing():
    logits, _ = _batch()
    y = torch.full((8,), 5)
    loss = GroupCrossEntropy(GROUPS, 1.0, 0.1)
    assert loss.within_group(logits, y).item() == 0.0


def test_within_group_value_matches_restricted_cross_entropy():
    logits, y = _batch()
    loss = GroupCrossEntropy(GROUPS, 1.0, 0.1)
    expected = []
    for i in range(len(y)):
        members = [k for k in range(6) if GROUPS[k] == GROUPS[y[i]]]
        sub = logits[i, members][None]
        tgt = torch.tensor([members.index(int(y[i]))])
        expected.append(0.0 if len(members) == 1 else
                        torch.nn.functional.cross_entropy(sub, tgt, label_smoothing=0.1).item())
    assert loss.within_group(logits, y).item() == pytest.approx(sum(expected) / len(expected))


def test_within_group_gradient_only_reaches_group_members():
    logits, y = _batch()
    logits.requires_grad_(True)
    GroupCrossEntropy(GROUPS, 1.0, 0.1).within_group(logits, y).backward()
    member = torch.tensor(GROUPS)[:, None] == torch.tensor(GROUPS)[None, :]
    outside = ~member[y]
    assert torch.all(logits.grad[outside] == 0)
    assert torch.isfinite(logits.grad).all()


def test_total_is_sum_of_terms_and_finite_in_half_precision():
    logits, y = _batch()
    loss = GroupCrossEntropy(GROUPS, 1.0, 0.1)
    total = loss(logits, y)
    ce = torch.nn.functional.cross_entropy(logits, y, label_smoothing=0.1)
    assert torch.allclose(total, ce + loss.within_group(logits, y))
    assert math.isfinite(loss(logits.half(), y).item())
