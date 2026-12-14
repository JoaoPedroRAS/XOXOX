# XOXOX

IA para um jogo da velha 5x5 por maioria de linhas, treinada no estilo AlphaZero (rede neural em grafo + busca em árvore MCTS), com um solver minimax que joga o final da partida de forma exata.

## Regras do jogo

- Tabuleiro 5x5. Os dois jogadores se alternam até preencher as 25 casas.
- São 12 linhas: 5 horizontais, 5 verticais e 2 diagonais.
- Cada linha é de quem tiver mais peças nela.
- Vence quem dominar mais linhas. Pode haver empate.

## Como jogar contra a IA

Requisitos: Python 3, `numpy`, `numba`, `torch` e `tkinter` (já vem com o Python do Windows).

```bash
pip install numpy numba torch
```

O jogo procura os pesos com o nome `checkpoint_gnn_ciclo_10.pt`, então faça uma cópia com esse nome:

```bash
cp pesos_finais.pt checkpoint_gnn_ciclo_10.pt
python IA_jogando.py
```

Na primeira execução há uma espera, enquanto o numba compila o motor.

Na janela você escolhe quem começa (você é o X, a IA é o O) e a estratégia da IA:

| Estratégia | Como funciona |
|---|---|
| Rede pura | MCTS com 400 simulações até o fim, sem solver |
| MCTS + minimax (padrão) | MCTS até o lance 15; do 16 em diante, minimax exato |

## Arquivos

| Arquivo | O que é |
|---|---|
| `IA_jogando.py` | Interface gráfica para jogar contra a IA (autocontido) |
| `codigo_treinamento.py` | Treinamento da rede |
| `pesos_finais.pt` | Pesos treinados (ciclo 10) |
| `gerador_de_estados.py` | Gera as aberturas únicas, descartando posições equivalentes por simetria |
| `codigo.py` | Avalia as aberturas com minimax e gera a tabela de pré-treino |
| `aberturas_5_lances.csv` | 17.449 aberturas de 5 lances (casas numeradas de 0 a 24) |
| `tabela_treino_completa_25.npz` | 52.347 posições avaliadas (`X`: tabuleiros, `Y`: nota de cada casa) |

Apesar do nome, a tabela atual cobre só as aberturas: as posições antes dos lances 1, 3 e 5, avaliadas com profundidade 6.

## Arquitetura da rede neural

A rede (`BoardGNN5x5`) é uma rede neural em grafo (GNN). Ela recebe um tabuleiro e responde duas perguntas: **onde jogar** e **quem está melhor**.

```
tabuleiro (25 x 3)
      │  + média das vizinhas (3) + marca de diagonal (1)
      ▼
entrada por casa (25 x 7)
      │  camada linear 7 → 64 + GELU
      ▼
4 camadas de grafo (25 x 64)
      ├──► política: 64 → 1 por casa ──► 25 notas
      └──► valor: média + máximo (128) → 64 → 1 ──► número de -1 a 1
```

### Passo 1: o tabuleiro vira números

Cada casa é descrita por 3 valores: `[minha, do oponente, vazia]`. O tabuleiro é sempre visto por quem vai jogar, então a mesma rede serve para os dois lados.

### Passo 2: o tabuleiro vira um grafo

Cada casa é um nó. Duas casas são vizinhas se dividem uma linha, coluna ou diagonal, ou seja, se disputam a mesma linha do placar. Isso forma uma matriz de adjacência `A` (25 x 25), normalizada para que `A · H` seja a **média das vizinhas**.

### Passo 3: montagem da entrada

Cada casa recebe 7 valores:

| Valores | Conteúdo |
|---|---|
| 3 | estado da própria casa |
| 3 | média do estado das vizinhas (`A · X`) |
| 1 | diagonais em que está: 0 (nenhuma), 0,5 (uma) ou 1 (centro) |

A marca de diagonal ajuda a rede a diferenciar as casas mesmo com o tabuleiro vazio.

Uma camada linear transforma esses 7 valores em um vetor de 64, seguido da ativação GELU.

### Passo 4: 4 camadas de troca de mensagens

Em cada camada, toda casa combina o que já sabe com a média do que as vizinhas sabem:

```
mensagem = A · H
H novo   = LayerNorm( H + GELU( W_eu·H + W_viz·mensagem + b ) )
```

- `W_eu` processa a própria casa e `W_viz` processa as vizinhas.
- O `H +` é uma conexão residual: a camada ajusta a informação em vez de substituí-la.
- A `LayerNorm` mantém os números em uma escala estável.

Os mesmos pesos valem para as 25 casas.

### Passo 5: saída de política (onde jogar)

Uma camada linear transforma os 64 valores de cada casa em 1 nota. As casas ocupadas são descartadas e um softmax converte as demais em probabilidades.

### Passo 6: saída de valor (quem está melhor)

A rede resume o tabuleiro juntando a **média** e o **máximo** das 25 casas (128 valores). Depois aplica `128 → 64`, GELU, `64 → 1` e `tanh`. O resultado vai de -1 (derrota) a +1 (vitória).

### Tamanho

| Parte | Parâmetros |
|---|---|
| Entrada | 512 |
| 4 camadas de grafo | 33.536 |
| Política | 65 |
| Valor | 8.321 |
| **Total** | **42.434** |

### Como a busca usa a rede

A rede não escolhe o lance sozinha. O MCTS usa a política para decidir quais lances explorar primeiro e o valor para avaliar as posições, sem precisar jogar até o fim. O lance escolhido é o mais visitado. Com poucas casas vazias, o solver exato substitui a estimativa da rede.

### Como a rede aprende

A função de erro soma duas partes:

- **Política:** entropia cruzada entre as probabilidades da rede e os lances preferidos pela busca (ou, no pré-treino, pelo minimax).
- **Valor:** erro quadrático entre a previsão e o resultado da partida (no pré-treino, a nota do minimax).

O otimizador é o AdamW, e nos ciclos a taxa de aprendizado cai de 0,001 para 0,0001.

## Treinamento

```bash
python codigo_treinamento.py
```

1. **Pré-treino** com a tabela `.npz`.
2. Em cada um dos **10 ciclos**, partidas contra uma heurística minimax até a IA atingir 50% de vitórias + empates (no máximo 3 blocos por ciclo).
3. Atingida a meta, **2000 partidas de self-play**.

Os checkpoints e o buffer de partidas são salvos em `saida_adjacencia/`, e o treino continua de onde parou. Usa GPU (CUDA) se houver.

## Recriar os dados

```bash
python gerador_de_estados.py 5   # gera aberturas_5_lances.csv
python codigo.py                 # gera tabela_treino_completa_25.npz
```

## Licença

MIT. Veja [LICENSE](LICENSE).
