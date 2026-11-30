"""Grupos morfológicos: protótipos, agrupamento e checagem (sem PyTorch)."""

import numpy as np
import pytest

from cerrado_flora.data.morph_groups import (
    average_linkage,
    class_prototypes,
    cluster_classes,
    cosine_distances,
    cut_linkage,
    load_groups,
    save_groups,
    within_group_error_share,
)


def _three_blobs(seed=0):
    """9 classes em 3 direções bem separadas (classes 0-2, 3-5, 6-8)."""
    rng = np.random.default_rng(seed)
    centers = np.eye(3) * 10
    protos = np.repeat(centers, 3, axis=0) + rng.normal(0, 0.3, (9, 3))
    return protos


def test_prototypes_are_unit_class_means():
    feats = np.array([[2.0, 0.0], [0.0, 3.0], [1.0, 1.0]])
    p = class_prototypes(feats, np.array([0, 0, 1]), 2)
    assert np.allclose(np.linalg.norm(p, axis=1), 1.0)
    assert np.allclose(p[0], [1, 1] / np.sqrt(2))  # média de (1,0) e (0,1)
    assert np.allclose(p[1], [1, 1] / np.sqrt(2))


def test_prototypes_require_every_class():
    with pytest.raises(ValueError):
        class_prototypes(np.ones((2, 2)), np.array([0, 0]), 2)


def test_clustering_recovers_separated_groups():
    groups, z = cluster_classes(_three_blobs(), 3)
    assert groups.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert z.shape == (8, 4) and z[-1, 3] == 9
    assert np.all(np.diff(z[:, 2]) >= -1e-12)  # ligação média é monotônica


def test_linkage_matches_scipy_when_available():
    hierarchy = pytest.importorskip("scipy.cluster.hierarchy")
    from scipy.spatial.distance import squareform

    rng = np.random.default_rng(1)
    d = cosine_distances(rng.normal(size=(12, 5)))
    ours = average_linkage(d)
    ref = hierarchy.linkage(squareform(d, checks=False), method="average")
    assert np.allclose(ours[:, 2], ref[:, 2]) and np.allclose(ours[:, 3], ref[:, 3])
    for k in (2, 4, 6):
        a = cut_linkage(ours, k)
        b = hierarchy.fcluster(ref, k, criterion="maxclust")
        # mesma partição (rótulos podem diferir)
        assert len({(x, y) for x, y in zip(a, b)}) == k


def test_cut_extremes():
    z = average_linkage(cosine_distances(_three_blobs()))
    assert cut_linkage(z, 1).tolist() == [0] * 9
    assert cut_linkage(z, 9).tolist() == list(range(9))


def test_within_group_error_share():
    groups = np.array([0, 0, 1, 1])
    cm = np.diag([5, 5, 5, 5])
    cm[0, 1] = 3  # erro dentro do grupo
    cm[0, 2] = 1  # erro fora do grupo
    r = within_group_error_share(cm, groups)
    assert r["n_errors"] == 4 and r["observed"] == pytest.approx(0.75)
    assert r["expected_random"] == pytest.approx(1 / 3)  # 1 parente entre 3 outras classes
    assert r["ratio"] == pytest.approx(2.25)


def test_groups_roundtrip_and_validation(tmp_path):
    p = tmp_path / "g.csv"
    save_groups(p, np.array([1, 0, 1]), ["a", "b", "c"])
    assert load_groups(p, 3).tolist() == [1, 0, 1]
    with pytest.raises(ValueError):
        load_groups(p, 4)
