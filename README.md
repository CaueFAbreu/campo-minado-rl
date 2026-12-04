# Campo Minado com Aprendizado por Reforço

Agente de aprendizado por reforço que aprende a jogar Campo Minado: a cada jogada, escolhe uma casa
para abrir, tentando abrir todas as casas seguras sem acertar uma mina.

## VÍDEO APRESENTAÇÃO FINAL

**[▶ VÍDEO APRESENTAÇÃO FINAL](https://youtu.be/fPXCKVZwveo)** (YouTube, 19 min 32 s): apresentação da DQN, do PPO e
da comparação entre os dois. Os slides estão em [apresentacao-dqn-ppo.pdf](entrega-03-ppo/apresentacao-dqn-ppo.pdf).

<sub>Cópia do vídeo no repositório: [gravacao-da-chamada.mp4](entrega-03-ppo/gravacao-da-chamada.mp4).</sub>

## Problema

Os números do tabuleiro permitem deduzir parte das jogadas, mas nem todas. Às vezes, há mais de uma
distribuição de minas possível, e é preciso arriscar. O agente não precisa saber onde está cada mina:
ele aprende quais casas têm mais chance de ser seguras.

## Modelagem (MDP)

| | |
|---|---|
| Ambiente | tabuleiro 9×9 com 10 minas, o tamanho mais usual; as minas são sorteadas a cada partida |
| Estado | tabuleiro visível: casas fechadas e números das casas abertas |
| Ações | escolher uma das 81 casas para abrir |
| Recompensa | +10 ao vencer · +1 ao abrir uma casa segura · −1 ao clicar em uma casa já aberta · −10 ao abrir uma mina |

Os valores da recompensa são um ponto de partida e serão testados.

Apresentação da entrega 1 em [slides.pdf](entrega-01-modelagem/slides.pdf).

## Avaliação

A métrica principal é a taxa de vitórias, nos mesmos tabuleiros de teste. O agente é comparado com
clicar ao acaso (piso) e com um resolvedor lógico (referência alta).

## Resultados da DQN (entrega 2)

Vitórias em 10.000 tabuleiros 9×9 de teste, que o agente não viu no treino:

| Política | Vitórias |
|---|---|
| Ao acaso | 0,0% |
| Resolvedor lógico (lógica + chute ao acaso) | 79,2% |
| Probabilidade exata (referência forte) | 90,2% |
| DQN inicial | 67,2% |
| DQN retreinada (simetrias no treino, taxa decrescente) | 71,6% |
| DQN com erro quadrático | 82,3% |
| **DQN final** (melhor versão na validação) | **87,3%** |
| Lógica + chute da DQN | 89,7% |

A DQN final é a rede treinada com erro quadrático, jogando com a média nas 8 simetrias. Todas as
versões, com e sem a média nas simetrias, estão em `resultados/resumo.json`.

![Curva de aprendizado](resultados/curva_aprendizado.png)

![Comparação final](resultados/comparacao_final.png)

- **Treino:** 3 sementes. A primeira rodada foi interrompida em cerca de 28 mil partidas, e as curvas
  dessa rodada foram reconstruídas dos registros em `resultados/logs/`. Depois, a semente 0 continuou
  em três etapas:
  1. até 100 mil partidas (`--continuar-de`);
  2. retreino de 98 mil a 140 mil (`resultados/ajuste/`), com `--aumentar` (cada lote do replay é girado
     ou espelhado ao acaso) e `--lr-final` (taxa de aprendizado caindo até 10⁻⁵ em forma de cosseno);
  3. de 134 mil a 176 mil com `--perda mse` (`resultados/mse/`). Esta etapa foi planejada até 194 mil
     e parou antes; a rede escolhida é a de 166 mil.
- **Erro quadrático em vez de Huber:** com recompensas de +1 e −10, a perda de Huber trata os erros
  grandes de forma linear e deixa quase iguais os valores de uma casa garantida e de uma arriscada. O
  erro quadrático aprende a média das recompensas e separa melhor os riscos. A DQN sozinha foi de 71,6%
  para 82,3%.
- **Média nas simetrias:** o jogo não muda se o tabuleiro for girado ou espelhado. Na hora de jogar, a
  rede avalia as 8 versões do tabuleiro, e a média dos valores Q decide a jogada. Isso rendeu de 5 a 14
  pontos sem treino a mais.
- **Probabilidade exata** ([campo_minado/politicas.py](campo_minado/politicas.py)): enumera todas as
  distribuições de minas compatíveis com os números e abre a casa com menor chance de mina. É a
  referência forte. A DQN final alcança 97% do resultado dela.
- **Onde a DQN perde:** 69% das derrotas da DQN inicial aconteceram quando havia uma casa que a lógica
  garantia ser segura. Ou seja, ela errava deduções.
- **Lógica + chute da DQN:** abre as casas que a lógica garante e só usa a DQN quando é preciso
  chutar. Fica a menos de meio ponto da probabilidade exata, então a DQN chuta quase tão bem quanto o
  cálculo exato.
- **Rede comparada:** em cada treino, escolhida entre as salvas pela taxa de vitórias em 2.000
  tabuleiros de validação, separados dos de teste. A versão final também é escolhida pela validação.
- **Vídeos** (em [entrega-02-resultados/](entrega-02-resultados/), com o slide da apresentação em PDF):
  a DQN inicial joga os mesmos 3 tabuleiros em 4 momentos do treino
  ([treino_9x9.mp4](entrega-02-resultados/treino_9x9.mp4)), e a DQN final joga 6 tabuleiros novos
  ([agente_final_9x9.mp4](entrega-02-resultados/agente_final_9x9.mp4), gerado por
  `python video_final.py`).
- **Demonstração ao vivo:** `python demo.py` abre uma janela em que a DQN final joga tabuleiros novos,
  mostrando a chance de mina que ela estima para cada casa.

### Detalhes da implementação

- **Jogo** ([campo_minado/ambiente.py](campo_minado/ambiente.py)): a primeira casa aberta nunca é
  mina. Se for, a mina vai para a primeira casa livre, então a mesma semente gera o mesmo tabuleiro
  para todas as políticas.
- **Resolvedor** ([campo_minado/politicas.py](campo_minado/politicas.py)): deduz casas seguras e minas
  a partir de cada número e de pares de números. Quando não há certeza, chuta ao acaso.
- **DQN** ([campo_minado/dqn.py](campo_minado/dqn.py)): rede só de convoluções, com 5 camadas de 32
  filtros. Ela recebe o tabuleiro em one-hot (fechada, 0 a 8) e dá um valor Q por casa.
- **Treino** ([treinar.py](treinar.py)): Double DQN com replay de 200 mil jogadas, rede-alvo copiada a
  cada 1.000 passos e γ = 0,1. Jogamos 32 partidas em paralelo, e ε cai de 1 até 0,01 nos primeiros
  30% do treino.
- **Recompensas:** as da modelagem. O agente só escolhe entre casas fechadas, então o −1 por clicar
  numa casa aberta nunca acontece no treino.

### Como rodar

No PowerShell, cada comando vai numa linha só. Use `--saida` com uma pasta nova para não
sobrescrever os resultados em `resultados/`.

```
pip install -r requirements.txt
python demo.py                                   # a DQN final jogando, numa janela
python treinar.py --tabuleiro 9x9 --episodios 2000 --saida teste    # treino curto de teste
python treinar.py --tabuleiro 9x9 --checkpoints --saida meu_treino  # treino completo (100 mil partidas)
python avaliar.py                                # compara as políticas e gera resultados/resumo.json
python graficos.py                               # gera os dois gráficos
python video.py --tabuleiro 9x9 --momentos 0 10000 30000 100000
```

Opções do `treinar.py` usadas nos retreinos: `--continuar-de <rede.pt>`, `--aumentar`,
`--lr-final 1e-5`, `--perda mse`.

## PPO e comparação com a DQN

Também treinamos um agente PPO (Proximal Policy Optimization) no mesmo jogo, com as mesmas
recompensas e os mesmos tabuleiros de teste e de validação da DQN.

A DQN aprende um valor Q para cada casa e abre a de maior valor. O PPO aprende direto a política, isto
é, a probabilidade de abrir cada casa. Junto com ela, aprende um crítico, que estima quanto vale o
tabuleiro. O ciclo de treino tem três passos:

1. O agente joga um pouco, sorteando as casas pela política.
2. Compara o resultado de cada jogada com o que o crítico esperava. Essa diferença é a vantagem.
3. Ajusta a política para repetir as jogadas que foram melhores que o esperado. A razão entre a política
   nova e a antiga fica limitada a [0,8; 1,2] (o "corte"), para a política não mudar demais de uma vez.

Vitórias em 10.000 tabuleiros 9×9 de teste:

| Política | Vitórias |
|---|---|
| Ao acaso | 0,0% |
| Resolvedor lógico (lógica + chute ao acaso) | 79,2% |
| Probabilidade exata (referência forte) | 90,2% |
| DQN final | 87,3% |
| PPO (150 mil partidas) | 69,6% |
| PPO + média nas simetrias | 79,7% |
| PPO ajustado (até 270 mil partidas) | 73,4% |
| PPO ajustado + média nas simetrias | 80,9% |
| **PPO final** (melhor versão na validação) | **80,9%** |
| Lógica + chute do PPO | 88,5% |
| Lógica + chute da DQN (para comparar) | 89,7% |

O PPO final é a rede ajustada de 227 mil partidas, com a média nas 8 simetrias. Todas as versões, com
a validação de cada uma, estão em `resultados/ppo/resumo_ppo.json`.

Apresentação da DQN, do PPO e da comparação em
[apresentacao-dqn-ppo.pdf](entrega-03-ppo/apresentacao-dqn-ppo.pdf).

![DQN e PPO durante o treino](resultados/ppo/curva_dqn_ppo.png)

![DQN e PPO nos 10.000 tabuleiros de teste](resultados/ppo/comparacao_dqn_ppo.png)

- **Rede** ([campo_minado/ppo.py](campo_minado/ppo.py)): usa a mesma base de convoluções da DQN, com 5
  camadas de 32 filtros. Tem duas saídas:
  - ator: dá uma nota por casa, e a política é a softmax dessas notas, só entre as casas fechadas;
  - crítico: estima o valor do tabuleiro a partir da média e do máximo das características.

  Na avaliação, o agente abre a casa de maior nota.
- **Treino** ([treinar_ppo.py](treinar_ppo.py)): 150 mil partidas, em 71 min. Configuração:
  - coleta: 64 partidas em paralelo, com 64 jogadas cada;
  - vantagem com GAE: γ = 0,9 e λ = 0,95;
  - atualização: 8 passadas por coleta, em lotes de 512, com corte de 0,2;
  - taxa de aprendizado: começa em 10⁻³ e cai em linha reta até 10⁻⁵;
  - bônus de entropia: 0,01.
- **Escala da recompensa:** com recompensas de −10 a +10, o erro do crítico dominava o gradiente, que é
  limitado a 0,5, e nos primeiros testes o ator quase não aprendia. No treino, multiplicamos as
  recompensas por 0,1. Isso não muda qual é a melhor jogada, e o agente passou a aprender.
- **Ajuste** (`resultados/ppo_ajuste/`): partimos da rede de 150 mil partidas e fizemos três testes
  curtos, até 170 mil partidas, com a taxa de aprendizado em 2·10⁻⁴ caindo até 10⁻⁵. Os testes foram
  comparados em 2.000 tabuleiros de validação:

  | Teste (rede de 170 mil partidas) | Sem a média | Com a média nas simetrias |
  |---|---|---|
  | Rede de partida (150 mil partidas) | 68,9% | 80,2% |
  | (a) só a taxa de aprendizado menor | 72,4% | 79,8% |
  | (b) + simetrias na coleta | 71,9% | 81,4% |
  | (c) + simetrias na coleta + entropia 0,003 | 71,2% | 82,2% |

  Com simetrias na coleta (`--simetria-treino`), cada tabuleiro aparece para a rede girado ou espelhado
  ao acaso, e a jogada é convertida de volta para a casa certa do tabuleiro real. O teste (c) ficou à
  frente e continuou por mais 100 mil partidas, até 270 mil (2 h 47 min no total do ajuste), com a
  taxa de aprendizado recomeçando em 2·10⁻⁴. Os testes (a) e (b) estão em `resultados/ppo_testes/`.
- **Testes depois do ajuste** (`resultados/ppo_testes2/`): partimos da rede de 270 mil partidas e
  treinamos mais 10 mil em 4 versões, comparadas na validação. Eles não entraram na versão final.
  - Com γ = 0,1, o mesmo da DQN, a rede sem a média foi de 72,7% (controle, com as mesmas opções) para
    77,2%.
  - Com a média nas simetrias, as 4 versões ficaram entre 84,1% e 85,6%, diferenças dentro do ruído.
  - Esses números mostram um limite do critério de escolha, o mesmo usado na DQN. A rede final é
    escolhida pela validação sem a média, e por isso ficaram de fora redes melhores com a média: a de
    270 mil partidas faz 84,5% na validação com a média, contra 81,5% da escolhida.
- **Média nas simetrias:** é a mesma da DQN, aplicada às notas do ator. Rendeu 10,1 pontos ao primeiro
  PPO (de 69,6% para 79,7%) e 7,5 ao PPO ajustado (de 73,4% para 80,9%).
- **PPO contra DQN:** a DQN fica 6,4 pontos à frente. Os motivos que vemos:
  1. **A DQN aproveita melhor cada partida.** Ela guarda as jogadas no replay e aprende com cada uma
     várias vezes. O PPO usa cada coleta só 8 vezes e depois a descarta, porque só pode aprender com as
     jogadas da política atual.
  2. **O sinal de aprendizado da DQN é mais direto.** No Campo Minado, a decisão é qual casa tem menos
     chance de ser mina. Com γ = 0,1, o valor Q de cada casa fica perto da recompensa imediata esperada,
     ou seja, reflete direto o risco. O PPO aprende pela vantagem, que depende da estimativa do crítico
     e é mais barulhenta.
  3. **O PPO erra jogadas óbvias, mas chuta bem.** Na combinação, a lógica abre as casas garantidas, e
     a rede só escolhe quando é preciso chutar. Essa combinação com o PPO chega a 88,5%, perto da mesma
     combinação com a DQN (89,7%). Os dois chutam quase igualmente bem, e a maior parte da diferença
     está nas casas que a lógica garantia. Sozinha, a DQN fica 2,4 pontos abaixo da sua combinação, e o
     PPO fica 7,6 pontos abaixo da dele. O PPO treina uma política que sorteia as jogadas, e assim a
     pressão para separar uma casa garantida de uma quase garantida é pequena.
  4. **Muitas casas e partidas longas.** São 81 casas para escolher, e cada partida tem muitas jogadas.
     Fica mais difícil para o PPO descobrir quais jogadas levaram à vitória ou à derrota.
  5. **Esforço de ajuste.** A DQN passou por várias rodadas de melhoria, e o PPO, por uma.

### Como rodar o PPO

```
python treinar_ppo.py --tabuleiro 9x9 --episodios 2000 --saida teste     # treino curto de teste
python treinar_ppo.py --tabuleiro 9x9 --checkpoints --saida meu_ppo      # treino completo (150 mil partidas)
python avaliar_ppo.py                                                   # avalia e gera resultados/ppo/resumo_ppo.json
python graficos_ppo.py                                                  # gera os dois gráficos da comparação
```

O ajuste foi feito com as opções `--lr 2e-4 --simetria-treino --entropia 0.003
--continuar-de <rede.pt>`.

## Equipe

- Cauê Fernando Faria Abreu
- Paulo Fernando Azevedo de Carvalho

Disciplina: Inteligência Artificial
