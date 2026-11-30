"""Gera os gráficos da comparação entre DQN e PPO.

    python graficos_ppo.py                         # só o 9x9 (o padrão)
    python graficos_ppo.py --tabuleiros 5x5 9x9    # um painel por tabuleiro

- resultados/ppo/curva_dqn_ppo.png: taxa de vitórias ao longo do treino, DQN (semente 0, primeiro
  treino, sem os retreinos) contra PPO (com o ajuste, quando existe), ambos avaliados em 1.000
  tabuleiros de teste, sem a média nas simetrias.
- resultados/ppo/comparacao_dqn_ppo.png: as versões finais nos 10.000 tabuleiros de teste.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from graficos import COR, FUNDO, GRADE, NOME_TAB, SUAVE, TINTA, eixo_porcentagem, pct

PASTA = Path("resultados/ppo")
COR_PPO = "#2E7D6F"


def curva(resumo, tabs):
    fig, eixos = plt.subplots(1, len(tabs), figsize=(8 * len(tabs) if len(tabs) > 1 else 11, 5.8 if len(tabs) > 1 else 6.4),
                              sharey=True, squeeze=False)
    eixos = eixos[0]
    for ax, tab in zip(eixos, tabs):
        eixo_porcentagem(ax)
        dqn = json.loads(Path(f"resultados/{tab}/dqn_semente0.json").read_text(encoding="utf-8"))["curva"]
        ppo = json.loads((PASTA / tab / "ppo_semente0.json").read_text(encoding="utf-8"))["curva"]
        # O PPO ajustado (resultados/ppo_ajuste) continua a mesma rede: entra como continuação da curva
        inicio_ajuste = None
        arq_ajuste = Path("resultados/ppo_ajuste") / tab / "ppo_semente0.json"
        if arq_ajuste.exists():
            ajuste = json.loads(arq_ajuste.read_text(encoding="utf-8"))["curva"]
            if ajuste[0]["episodio"] >= 0.9 * ppo[-1]["episodio"]:
                inicio_ajuste = ajuste[0]["episodio"] / 1000
                ppo = [p for p in ppo if p["episodio"] < ajuste[0]["episodio"]] + ajuste
        x_fim = max(dqn[-1]["episodio"], ppo[-1]["episodio"]) / 1000
        if inicio_ajuste is not None:
            ax.axvline(inicio_ajuste, color=GRADE, lw=1, zorder=0)
            ax.text(inicio_ajuste - x_fim * 0.008, 0.97, "ajuste do PPO: simetrias\nno treino, menos entropia →",
                    ha="right", va="top", fontsize=12.5, color=SUAVE, linespacing=1.15)
        v = resumo[tab]["Resolvedor lógico"]
        ax.axhline(v, color=COR["Resolvedor lógico"], lw=2)
        # No canto direito, do lado da linha em que a curva do PPO não termina, para não cobrir o rótulo
        if ppo[-1]["vitorias"] > v:
            ax.text(x_fim, v - 0.025, f"Resolvedor lógico: {pct(v)}", ha="right", va="top", fontsize=14,
                    color=TINTA)
        else:
            ax.text(x_fim, v + 0.02, f"Resolvedor lógico: {pct(v)}", ha="right", va="bottom", fontsize=14,
                    color=TINTA)
        for pontos, cor, rotulo in ((dqn, COR["DQN"], "DQN"), (ppo, COR_PPO, "PPO")):
            x = [p["episodio"] / 1000 for p in pontos]
            y = [p["vitorias"] for p in pontos]
            ax.plot(x, y, color=cor, lw=2.5, solid_capstyle="round")
            ax.text(x[-1] + x_fim * 0.01, y[-1], rotulo, va="center", fontsize=14, fontweight="bold", color=TINTA)
        ax.set_title(NOME_TAB[tab], loc="left", fontsize=18, fontweight="bold", color=TINTA, pad=12)
        ax.set_xlabel("Partidas de treino (mil)")
        ax.set_xlim(0, x_fim * 1.08)
    eixos[0].set_ylabel("Vitórias em 1.000 tabuleiros de teste")
    linhas = [plt.Line2D([], [], color=c, lw=2.5) for c in (COR["Resolvedor lógico"], COR["DQN"], COR_PPO)]
    fig.legend(linhas, ["Resolvedor lógico", "DQN (primeiro treino, semente 0)", "PPO (semente 0)"],
               loc="upper right", ncol=3, frameon=False, fontsize=14, bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93 if len(tabs) > 1 else 0.91), w_pad=3)
    fig.savefig(PASTA / "curva_dqn_ppo.png", dpi=150, facecolor=FUNDO)
    plt.close(fig)


def comparacao(resumo, tabs):
    barras = [
        ("Ao acaso", COR["Ao acaso"], lambda r: r["Ao acaso"]),
        ("Resolvedor lógico", COR["Resolvedor lógico"], lambda r: r["Resolvedor lógico"]),
        ("Probabilidade exata", "#6A5A93", lambda r: r["Probabilidade exata"]),
        ("DQN final", COR["DQN"], lambda r: r["DQN final"]["vitorias"]),
        ("PPO final", COR_PPO, lambda r: r["PPO final"]["vitorias"]),
    ]
    fig, eixos = plt.subplots(len(tabs), 1, figsize=(9.6, 2.9 * len(tabs) + 0.6), sharex=True, squeeze=False)
    for ax, tab in zip(eixos[:, 0], tabs):
        y = np.arange(len(barras))[::-1]
        for yi, (rotulo, cor, valor) in zip(y, barras):
            v = valor(resumo[tab])
            ax.barh(yi, v, 0.62, color=cor, lw=0)
            ax.text(v + 0.012, yi, pct(v, 1), va="center", fontsize=15, color=TINTA,
                    fontweight="bold" if rotulo in ("DQN final", "PPO final") else "normal")
        ax.set_yticks(y)
        ax.set_yticklabels([b[0] for b in barras], fontsize=15, color=TINTA)
        ax.set_xlim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_xticklabels([f"{int(v * 100)}%" for v in np.linspace(0, 1, 6)])
        ax.grid(axis="x", color=GRADE, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines["bottom"].set_visible(False)
        ax.set_title(NOME_TAB[tab], loc="left", fontsize=17, fontweight="bold", color=TINTA, pad=8)
    eixos[-1, 0].set_xlabel("Vitórias em 10.000 tabuleiros de teste", color=SUAVE)
    fig.tight_layout(h_pad=1.5)
    fig.savefig(PASTA / "comparacao_dqn_ppo.png", dpi=150, facecolor=FUNDO)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tabuleiros", nargs="+", choices=list(NOME_TAB), default=["9x9"])
    resumo = json.loads((PASTA / "resumo_ppo.json").read_text(encoding="utf-8"))
    tabs = [t for t in NOME_TAB if t in p.parse_args().tabuleiros and t in resumo]
    curva(resumo, tabs)
    comparacao(resumo, tabs)
    print("gráficos salvos em", PASTA)
