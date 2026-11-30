"""Grupos morfológicos (visuais) de classes para a perda por grupo.

Protocolo (docs/decisoes.md, 2026-11-30): características de um modelo auto-supervisionado
pré-treinado e congelado (DINOv2), extraídas só das fotos de **treino**; protótipo de cada
espécie = média das características normalizadas; agrupamento hierárquico dos protótipos com
distância de cosseno e ligação média (UPGMA), cortado em um número de grupos fixado antes.

O agrupamento é implementado em NumPy (30 protótipos): determinístico, sem depender da
versão do scikit-learn, e testável sem PyTorch. A matriz de ligação segue o formato do
SciPy (`scipy.cluster.hierarchy.dendrogram` pode desenhá-la).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(n == 0):
        raise ValueError("vetor nulo não pode ser normalizado")
    return x / n


def class_prototypes(features: np.ndarray, labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Média das características normalizadas (L2) de cada classe, renormalizada."""
    f = _normalize(np.asarray(features, dtype=np.float64))
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=n_classes)
    if len(counts) != n_classes or np.any(counts == 0):
        raise ValueError("toda classe precisa de ao menos uma foto (e rótulos < n_classes)")
    protos = np.zeros((n_classes, f.shape[1]))
    np.add.at(protos, labels, f)
    return _normalize(protos / counts[:, None])


def cosine_distances(protos: np.ndarray) -> np.ndarray:
    p = _normalize(np.asarray(protos, dtype=np.float64))
    d = np.clip(1.0 - p @ p.T, 0.0, None)
    np.fill_diagonal(d, 0.0)
    return d


def average_linkage(dist: np.ndarray) -> np.ndarray:
    """Agrupamento hierárquico com ligação média; matriz de ligação no formato do SciPy.

    Linha t: [id_a, id_b, distância, n_membros]; o novo grupo recebe o id n + t. Em caso de
    empate, une o par de menor (id_a, id_b) entre os grupos ativos, na ordem de criação.
    """
    n = len(dist)
    d = np.array(dist, dtype=np.float64)
    ids = list(range(n))          # id de cada linha ativa de `d`
    sizes = [1] * n
    z = np.zeros((n - 1, 4))
    for t in range(n - 1):
        m = len(ids)
        iu = np.triu_indices(m, 1)
        k = int(np.argmin(d[iu]))
        i, j = int(iu[0][k]), int(iu[1][k])
        a, b = sorted((ids[i], ids[j]))
        z[t] = (a, b, d[i, j], sizes[i] + sizes[j])
        # UPGMA: média das distâncias ponderada pelo tamanho dos grupos unidos
        new = (sizes[i] * d[i] + sizes[j] * d[j]) / (sizes[i] + sizes[j])
        keep = [r for r in range(m) if r not in (i, j)]
        d = np.vstack([np.hstack([d[np.ix_(keep, keep)], new[keep, None]]),
                       np.append(new[keep], 0.0)])
        ids = [ids[r] for r in keep] + [n + t]
        sizes = [sizes[r] for r in keep] + [sizes[i] + sizes[j]]
    return z


def cut_linkage(z: np.ndarray, n_groups: int) -> np.ndarray:
    """Grupo de cada classe após as primeiras n - n_groups uniões.

    Grupos numerados por ordem de aparição do menor índice de classe (o grupo 0 contém a
    classe 0), para que a numeração não dependa de detalhes do algoritmo.
    """
    n = len(z) + 1
    if not 1 <= n_groups <= n:
        raise ValueError(f"n_groups deve estar entre 1 e {n}")
    members = {i: [i] for i in range(n)}
    for t in range(n - n_groups):
        a, b = int(z[t, 0]), int(z[t, 1])
        members[n + t] = members.pop(a) + members.pop(b)
    groups = np.empty(n, dtype=np.int64)
    for g, cls in enumerate(sorted(members.values(), key=min)):
        groups[cls] = g
    return groups


def cluster_classes(protos: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray]:
    """(grupo de cada classe, matriz de ligação)."""
    z = average_linkage(cosine_distances(protos))
    return cut_linkage(z, n_groups), z


def within_group_error_share(cm: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    """Fração dos erros que caem no grupo da classe correta, e a esperada ao acaso.

    `cm`: linhas = classe verdadeira, colunas = predita. Ao acaso, os erros de cada classe
    verdadeira se espalhariam uniformemente pelas outras n - 1 classes.
    """
    cm = np.asarray(cm, dtype=np.float64)
    groups = np.asarray(groups)
    n = len(groups)
    same = groups[:, None] == groups[None, :]
    errors = cm * ~np.eye(n, dtype=bool)
    n_err = errors.sum()
    if n_err == 0:
        raise ValueError("sem erros na matriz de confusão")
    observed = (errors * same).sum() / n_err
    per_class_expected = (same.sum(axis=1) - 1) / (n - 1)
    expected = (errors.sum(axis=1) * per_class_expected).sum() / n_err
    return {"n_errors": float(n_err), "observed": float(observed),
            "expected_random": float(expected), "ratio": float(observed / expected)
            if expected > 0 else float("inf")}


def save_groups(path: str | Path, groups: np.ndarray, names: list[str]) -> None:
    pd.DataFrame({"class_index": np.arange(len(groups)), "scientific_name": names,
                  "group": groups}).to_csv(path, index=False)


def load_groups(path: str | Path, n_classes: int) -> np.ndarray:
    """Grupo de cada classe (índice = class_index); exige todas as classes uma vez."""
    df = pd.read_csv(path)
    idx = df["class_index"].to_numpy()
    if sorted(idx.tolist()) != list(range(n_classes)):
        raise ValueError(f"{path}: class_index deve cobrir 0..{n_classes - 1} exatamente uma vez")
    groups = np.empty(n_classes, dtype=np.int64)
    groups[idx] = df["group"].to_numpy()
    return groups
