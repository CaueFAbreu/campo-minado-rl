"""Rede ator-crítico para o PPO no Campo Minado.

Usa a mesma base convolucional da DQN (o tabuleiro visível inteiro em one-hot) e tem duas saídas:
- ator: uma nota (logit) por casa; a política é a softmax dessas notas, só entre as casas fechadas;
- crítico: o valor do tabuleiro, calculado a partir da média e do máximo das características.

O `forward` devolve só as notas do ator. Assim a rede funciona com as mesmas funções de avaliação
da DQN (`avaliar`, `PoliticaDQN`, média nas simetrias): a jogada gulosa é a casa de maior nota.
"""

import torch
from torch import nn

from .dqn import N_CANAIS_ENTRADA

MASCARA = -1e8  # nota das casas abertas: probabilidade zero, sem gerar NaN na entropia


class RedeAtorCritico(nn.Module):
    def __init__(self, canais=32, camadas=5):
        super().__init__()
        partes = [nn.Conv2d(N_CANAIS_ENTRADA, canais, 3, padding=1), nn.ReLU()]
        for _ in range(camadas - 1):
            partes += [nn.Conv2d(canais, canais, 3, padding=1), nn.ReLU()]
        self.base = nn.Sequential(*partes)
        self.ator = nn.Conv2d(canais, 1, 1)
        self.critico = nn.Sequential(nn.Linear(2 * canais, 64), nn.ReLU(), nn.Linear(64, 1))

    def ambos(self, x):
        """Notas do ator (B, casas) e valor do crítico (B,)."""
        h = self.base(x)
        notas = self.ator(h).flatten(1)
        resumo = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        return notas, self.critico(resumo).squeeze(1)

    def forward(self, x):
        return self.ator(self.base(x)).flatten(1)


def distribuicao(notas, mascara):
    """Política: softmax das notas só entre as casas fechadas."""
    return torch.distributions.Categorical(logits=notas.masked_fill(~mascara, MASCARA))
