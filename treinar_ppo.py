"""Treina um agente PPO no Campo Minado e salva a curva de aprendizado e a rede.

Exemplos (no PowerShell, cada comando numa linha só):
    python treinar_ppo.py --tabuleiro 5x5 --episodios 2000 --saida teste
    python treinar_ppo.py --tabuleiro 9x9 --checkpoints

Mesmo ambiente, mesmas recompensas e mesmos tabuleiros de teste da DQN (treinar.py), para que a
comparação seja justa. A cada --avaliar-cada partidas, a política gulosa (casa de maior
probabilidade) joga os 1.000 tabuleiros de teste, e o resultado entra na curva.

O ciclo do PPO:
1. Coleta: as partidas paralelas jogam --passos jogadas cada, sorteando as casas pela política.
2. Vantagem (GAE): quanto cada jogada foi melhor do que o crítico esperava.
3. Atualização: algumas passadas sobre essa experiência, com a razão entre a política nova e a
   antiga limitada a [1 - corte, 1 + corte], para a política não mudar demais de uma vez.
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from campo_minado.ambiente import CampoMinado
from campo_minado.dqn import SIMETRIAS, avaliar, codificar, mascara_fechadas, transformar
from campo_minado.ppo import RedeAtorCritico, distribuicao
from treinar import SEMENTES_TESTE, TABULEIROS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tabuleiro", choices=TABULEIROS, default="9x9")
    p.add_argument("--semente", type=int, default=0)
    p.add_argument("--episodios", type=int, default=150_000)
    p.add_argument("--paralelos", type=int, default=64, help="partidas jogadas ao mesmo tempo")
    p.add_argument("--passos", type=int, default=64, help="jogadas por partida paralela em cada coleta")
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--lambda-gae", type=float, default=0.95)
    p.add_argument("--corte", type=float, default=0.2, help="limite da razão entre política nova e antiga")
    p.add_argument("--epocas", type=int, default=8, help="passadas sobre cada coleta")
    p.add_argument("--lote", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-final", type=float, default=1e-5)
    p.add_argument("--entropia", type=float, default=0.01, help="peso do bônus de entropia")
    p.add_argument("--peso-valor", type=float, default=0.5)
    p.add_argument("--escala-recompensa", type=float, default=0.1,
                   help="multiplica as recompensas no treino (−10..+10 vira −1..+1); não muda a melhor jogada")
    p.add_argument("--simetria-treino", action="store_true",
                   help="na coleta, mostra cada tabuleiro girado/espelhado ao acaso (o jogo é simétrico)")
    p.add_argument("--canais", type=int, default=32)
    p.add_argument("--camadas", type=int, default=5)
    p.add_argument("--avaliar-cada", type=int, default=5000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--checkpoints", action="store_true", help="salva a rede em cada avaliação")
    p.add_argument("--continuar-de", metavar="CHECKPOINT",
                   help="retoma de uma rede salva (o número de partidas vem do nome, ex.: ep0050000.pt)")
    p.add_argument("--saida", default="resultados/ppo")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.semente)
    rng = np.random.default_rng(args.semente)
    linhas, colunas, minas = TABULEIROS[args.tabuleiro]

    rede = RedeAtorCritico(args.canais, args.camadas)
    otimizador = torch.optim.Adam(rede.parameters(), lr=args.lr, eps=1e-5)

    envs = [CampoMinado(linhas, colunas, minas) for _ in range(args.paralelos)]
    for i, env in enumerate(envs):  # sementes de treino separadas das de teste
        env.rng = np.random.default_rng([1000 + args.semente, i])
    estados = np.stack([env.reset() for env in envs])

    pasta = Path(args.saida) / args.tabuleiro
    pasta_ckpt = pasta / f"checkpoints_semente{args.semente}"
    nome = f"ppo_semente{args.semente}"
    curva, vitorias_recentes = [], []
    episodios = proxima_avaliacao = 0
    inicio = time.time()

    if args.continuar_de:
        rede.load_state_dict(torch.load(args.continuar_de))
        episodios = proxima_avaliacao = int(re.search(r"ep(\d+)", Path(args.continuar_de).stem)[1])
        anterior = pasta / f"{nome}.json"
        if anterior.exists():
            dados = json.loads(anterior.read_text(encoding="utf-8"))
            curva = [c for c in dados["curva"] if c["episodio"] < episodios]
            inicio -= dados.get("tempo_s", 0)
        print(f"retomando de {args.continuar_de} ({episodios} partidas)", flush=True)
    episodio_inicial = episodios

    def salvar():
        """Salva a curva e a rede a cada avaliação: se o treino parar, o que já foi feito fica salvo."""
        pasta.mkdir(parents=True, exist_ok=True)
        torch.save(rede.state_dict(), pasta / f"{nome}.pt")
        with open(pasta / f"{nome}.json", "w", encoding="utf-8") as f:
            json.dump({"algoritmo": "PPO", "config": vars(args), "curva": curva,
                       "tempo_s": round(time.time() - inicio)}, f, indent=1)

    T, N = args.passos, args.paralelos
    medidas = {}  # da última atualização, para acompanhar o treino
    # Para --simetria-treino: em cada simetria, a casa do tabuleiro real que corresponde a cada casa
    # do tabuleiro girado.
    casa_real = [transformar(torch.arange(linhas * colunas).view(linhas, colunas), k, e).flatten().numpy()
                 for k, e in SIMETRIAS]
    while episodios < args.episodios:
        # Avaliação periódica nos tabuleiros de teste, com a política gulosa
        if episodios >= proxima_avaliacao:
            taxa = avaliar(rede, linhas, colunas, minas, SEMENTES_TESTE)
            curva.append({"episodio": episodios, "vitorias": taxa})
            treino = np.mean(vitorias_recentes[-2000:]) if vitorias_recentes else 0
            extra = "  ".join(f"{k} {v:.3f}" for k, v in medidas.items())
            print(f"ep {episodios:>7}  teste {taxa:6.1%}  treino {treino:6.1%}  "
                  f"{time.time() - inicio:6.0f}s  {extra}", flush=True)
            proxima_avaliacao = episodios + args.avaliar_cada
            if args.checkpoints:
                pasta_ckpt.mkdir(parents=True, exist_ok=True)
                torch.save(rede.state_dict(), pasta_ckpt / f"ep{episodios:07d}.pt")
            salvar()

        # 1. Coleta: T jogadas em cada uma das N partidas, sorteando pela política atual
        s_buf = np.zeros((T, N, linhas, colunas), dtype=np.int8)
        a_buf = torch.zeros(T, N, dtype=torch.long)
        logp_buf = torch.zeros(T, N)
        v_buf = torch.zeros(T, N)
        r_buf = torch.zeros(T, N)
        fim_buf = torch.zeros(T, N)
        with torch.no_grad():
            for t in range(T):
                if args.simetria_treino:
                    # Cada partida mostra o tabuleiro girado/espelhado ao acaso; a jogada é sorteada
                    # nesse tabuleiro e depois levada de volta para a casa certa do tabuleiro real.
                    sims = rng.integers(len(SIMETRIAS), size=N)
                    vistos = np.stack([transformar(torch.as_tensor(estados[i]), *SIMETRIAS[sims[i]]).numpy()
                                       for i in range(N)])
                else:
                    vistos = estados
                notas, valor = rede.ambos(codificar(vistos))
                dist = distribuicao(notas, mascara_fechadas(vistos))
                acoes = dist.sample()
                s_buf[t], a_buf[t], logp_buf[t], v_buf[t] = vistos, acoes, dist.log_prob(acoes), valor
                for i, env in enumerate(envs):
                    acao = int(casa_real[sims[i]][acoes[i]]) if args.simetria_treino else int(acoes[i])
                    proximo, r, terminou, info = env.step(acao)
                    r_buf[t, i], fim_buf[t, i] = r * args.escala_recompensa, float(terminou)
                    if terminou:
                        episodios += 1
                        vitorias_recentes.append(info["venceu"])
                        proximo = env.reset()
                    estados[i] = proximo
            _, v_seguinte = rede.ambos(codificar(estados))

        # 2. Vantagem com GAE: começa no fim da coleta e volta no tempo
        vantagem = torch.zeros(T, N)
        acumulado = torch.zeros(N)
        for t in reversed(range(T)):
            continua = 1.0 - fim_buf[t]
            v_prox = v_seguinte if t == T - 1 else v_buf[t + 1]
            delta = r_buf[t] + args.gamma * v_prox * continua - v_buf[t]
            acumulado = delta + args.gamma * args.lambda_gae * continua * acumulado
            vantagem[t] = acumulado
        retorno = vantagem + v_buf

        s = s_buf.reshape(T * N, linhas, colunas)
        a, logp_antigo = a_buf.flatten(), logp_buf.flatten()
        vant, ret = vantagem.flatten(), retorno.flatten()
        vant = (vant - vant.mean()) / (vant.std() + 1e-8)

        # Taxa de aprendizado cai em linha reta até --lr-final
        progresso = min(1.0, (episodios - episodio_inicial) / max(1, args.episodios - episodio_inicial))
        for grupo in otimizador.param_groups:
            grupo["lr"] = args.lr + (args.lr_final - args.lr) * progresso

        # 3. Atualização: algumas passadas em lotes, com a razão limitada pelo corte
        soma = {"entropia": 0.0, "kl": 0.0, "cortado": 0.0, "erro_valor": 0.0}
        n_lotes = 0
        for _ in range(args.epocas):
            for idx in torch.randperm(T * N).split(args.lote):
                est = s[idx.numpy()]
                notas, valor = rede.ambos(codificar(est))
                dist = distribuicao(notas, mascara_fechadas(est))
                razao = torch.exp(dist.log_prob(a[idx]) - logp_antigo[idx])
                perda_politica = -torch.min(razao * vant[idx],
                                            razao.clamp(1 - args.corte, 1 + args.corte) * vant[idx]).mean()
                perda_valor = F.mse_loss(valor, ret[idx])
                perda = perda_politica + args.peso_valor * perda_valor - args.entropia * dist.entropy().mean()
                otimizador.zero_grad()
                perda.backward()
                torch.nn.utils.clip_grad_norm_(rede.parameters(), 0.5)
                otimizador.step()
                with torch.no_grad():
                    log_razao = torch.log(razao)
                    soma["entropia"] += dist.entropy().mean().item()
                    soma["kl"] += ((razao - 1) - log_razao).mean().item()
                    soma["cortado"] += ((razao - 1).abs() > args.corte).float().mean().item()
                    soma["erro_valor"] += perda_valor.item()
                n_lotes += 1
        medidas = {k: v / n_lotes for k, v in soma.items()}

    taxa = avaliar(rede, linhas, colunas, minas, SEMENTES_TESTE)
    curva.append({"episodio": episodios, "vitorias": taxa})
    print(f"final: {taxa:.1%} de vitórias em {time.time() - inicio:.0f}s", flush=True)
    if args.checkpoints:
        pasta_ckpt.mkdir(parents=True, exist_ok=True)
        torch.save(rede.state_dict(), pasta_ckpt / f"ep{episodios:07d}.pt")
    salvar()


if __name__ == "__main__":
    main()
