"""Avalia o PPO nos mesmos 10.000 tabuleiros de teste da DQN.

    python avaliar_ppo.py                       # só o 9x9 (o padrão)
    python avaliar_ppo.py --tabuleiros 5x5 9x9  # os dois (os que não forem pedidos ficam como estavam)

Para cada treino do PPO, a rede comparada é escolhida entre as salvas durante o treino
(`treinar_ppo.py --checkpoints`) pela taxa de vitórias em 2.000 tabuleiros de VALIDAÇÃO, separados
do teste, igual à DQN. A versão final (treino e com ou sem a média nas 8 simetrias) também é
escolhida pela validação. As referências e a DQN final vêm de resultados/resumo.json (avaliar.py).
Gera resultados/ppo/resumo_ppo.json e resultados/ppo/<tabuleiro>/ppo_final.pt.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch

from avaliar import SEMENTES_TESTE, SEMENTES_VALIDACAO
from campo_minado.ambiente import CampoMinado
from campo_minado.dqn import LogicaComChuteDQN, avaliar
from campo_minado.politicas import jogar
from campo_minado.ppo import RedeAtorCritico
from treinar import TABULEIROS

RESULTADOS = Path("resultados")
PASTA = RESULTADOS / "ppo"
SEMENTE = 0

# Treinos do PPO: (nome, pasta com ppo_semente0.json e checkpoints_semente0/)
TREINOS = [
    ("PPO", RESULTADOS / "ppo"),
    # retomado do PPO com taxa de aprendizado menor, simetrias na coleta e menos entropia
    ("PPO ajustado", RESULTADOS / "ppo_ajuste"),
]


def melhor_checkpoint(pasta, linhas, colunas, minas):
    cfg = json.loads((pasta / f"ppo_semente{SEMENTE}.json").read_text(encoding="utf-8"))["config"]
    melhor = None
    for arq in sorted((pasta / f"checkpoints_semente{SEMENTE}").glob("ep*.pt")):
        rede = RedeAtorCritico(cfg["canais"], cfg["camadas"])
        rede.load_state_dict(torch.load(arq))
        validacao = avaliar(rede, linhas, colunas, minas, SEMENTES_VALIDACAO)
        if melhor is None or validacao > melhor[0]:
            melhor = (validacao, arq, rede)
    return melhor[1], melhor[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tabuleiros", nargs="+", choices=TABULEIROS, default=["9x9"])
    args = p.parse_args()
    resumo_dqn = json.loads((RESULTADOS / "resumo.json").read_text(encoding="utf-8"))
    arq_resumo = PASTA / "resumo_ppo.json"
    resumo = json.loads(arq_resumo.read_text(encoding="utf-8")) if arq_resumo.exists() else {}
    for tab in args.tabuleiros:
        linhas, colunas, minas = TABULEIROS[tab]
        variantes, redes, tempos = {}, {}, {}
        for nome, pasta_treino in TREINOS:
            pasta = pasta_treino / tab
            if not (pasta / f"checkpoints_semente{SEMENTE}").exists():
                continue
            tempos[nome] = json.loads((pasta / f"ppo_semente{SEMENTE}.json").read_text(encoding="utf-8")).get("tempo_s")
            arq, rede = melhor_checkpoint(pasta, linhas, colunas, minas)
            for simetria in (False, True):
                rotulo = nome + (" + média nas simetrias" if simetria else "")
                variantes[rotulo] = {
                    "vitorias": avaliar(rede, linhas, colunas, minas, SEMENTES_TESTE, simetria=simetria),
                    "validacao": avaliar(rede, linhas, colunas, minas, SEMENTES_VALIDACAO, simetria=simetria),
                    "checkpoint": str(arq.relative_to(RESULTADOS)).replace("\\", "/"),
                    "simetria": simetria,
                }
                redes[rotulo] = (rede, arq, simetria)
                print(tab, rotulo, variantes[rotulo], flush=True)
        if not variantes:
            continue

        # Versão final: a de melhor validação
        final = max(variantes, key=lambda k: variantes[k]["validacao"])
        rede, arq, simetria = redes[final]
        shutil.copy(arq, PASTA / tab / "ppo_final.pt")

        r = {k: resumo_dqn[tab][k] for k in ("Ao acaso", "Resolvedor lógico", "Probabilidade exata")}
        r["DQN final"] = resumo_dqn[tab]["DQN final"]
        r["variantes"] = variantes
        r["PPO final"] = dict(variantes[final], versao=final)
        env = CampoMinado(linhas, colunas, minas)
        r["Lógica + chute do PPO"] = jogar(LogicaComChuteDQN(rede, simetria), env, SEMENTES_TESTE)
        r["tempo_treino_s"] = tempos
        print(tab, "final:", final, r["PPO final"]["vitorias"], "| lógica + chute do PPO:",
              r["Lógica + chute do PPO"], flush=True)
        resumo[tab] = r
    arq_resumo.write_text(json.dumps(resumo, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
