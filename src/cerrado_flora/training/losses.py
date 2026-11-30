"""Perda por grupo morfológico (protocolo em docs/decisoes.md, 2026-11-30).

    L = CE(todas as classes) + λ · CE(só as classes do grupo da classe correta)

O segundo termo é uma entropia cruzada restrita ao grupo: os logits das classes de fora do
grupo são ignorados, o que concentra o aprendizado em separar a classe correta das classes
visualmente parecidas. O *label smoothing* ε vale nos dois termos; no segundo, a massa ε é
distribuída só entre os membros do grupo (como `nn.CrossEntropyLoss` faz entre todas as
classes). Em um grupo de uma só classe o segundo termo é zero.
"""

from __future__ import annotations

import torch
from torch import nn


class GroupCrossEntropy(nn.Module):
    def __init__(self, groups, lam: float = 1.0, label_smoothing: float = 0.0):
        super().__init__()
        g = torch.as_tensor(groups, dtype=torch.long)
        self.register_buffer("same_group", g[:, None] == g[None, :])
        self.lam = float(lam)
        self.eps = float(label_smoothing)
        self.ce = nn.CrossEntropyLoss(label_smoothing=self.eps)

    def within_group(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        member = self.same_group[target]                       # (B, K)
        z = logits.float().masked_fill(~member, float("-inf"))
        logp = torch.log_softmax(z, dim=1)
        # zera as posições de fora do grupo (evita 0 · -inf = nan); gradiente nulo nelas
        logp = torch.where(member, logp, torch.zeros_like(logp))
        nll = -logp.gather(1, target[:, None]).squeeze(1)
        smooth = -logp.sum(dim=1) / member.sum(dim=1)
        return ((1.0 - self.eps) * nll + self.eps * smooth).mean()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = self.ce(logits, target)
        if self.lam:
            loss = loss + self.lam * self.within_group(logits, target)
        return loss
