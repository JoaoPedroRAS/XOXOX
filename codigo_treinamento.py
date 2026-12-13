from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import math
import os
from pathlib import Path
import re
import time

import numpy as np
from numba import njit
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ==============================================================================
# CONFIGURAÇÃO DA PASTA LOCAL
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
# Tudo o que este script GRAVA vai para uma subpasta própria, com nomes
# próprios. Nada da rede antiga é sobrescrito.
PASTA_SAIDA = str(BASE_DIR / "saida_adjacencia")
os.makedirs(PASTA_SAIDA, exist_ok=True)

# Versão da arquitetura gravada nos checkpoints. [CORREÇÃO #13]
# Se mudar a rede, mude a string: checkpoints de outra versão são ignorados
# com aviso, em vez de estourar erro no load_state_dict.
VERSAO_ARQUITETURA = "adjacencia_casa_v1"


# ==============================================================================
# 1. REGRAS DO JOGO 5x5 + SIMETRIAS DIEDRAIS (D4)
# ==============================================================================
INF = 10**9

# 12 linhas: 5 linhas, 5 colunas, 2 diagonais (índices 0..24).
COMBOS = np.array(
    [[r * 5 + c for c in range(5)] for r in range(5)]
    + [[r * 5 + c for r in range(5)] for c in range(5)]
    + [[i * 6 for i in range(5)], [4 + i * 4 for i in range(5)]],
    dtype=np.int64,
)

DIAG_POS = np.concatenate([COMBOS[10], COMBOS[11]])

# Para cada casa, as linhas (até 4) que passam por ela; -1 = vazio.
CELL_COMBOS = -np.ones((25, 4), dtype=np.int64)
for _i in range(12):
    for _p in COMBOS[_i]:
        _k = 0
        while CELL_COMBOS[_p, _k] != -1:
            _k += 1
        CELL_COMBOS[_p, _k] = _i

TAB = np.zeros((6, 6), dtype=np.int64)
for (_m, _o), _v in {
    (1, 0): 100, (2, 0): 140, (3, 0): 150, (4, 0): 100, (5, 0): 80,
    (1, 1): 0,   (2, 1): 100, (3, 1): 140, (4, 1): 80,
    (2, 2): 0,   (3, 2): 100,
}.items():
    TAB[_m, _o] = _v

_rng_zob = np.random.default_rng(12345)
ZOB = _rng_zob.integers(1, 2**62, size=(25, 2), dtype=np.int64)
ZSIDE = int(_rng_zob.integers(1, 2**62))

TT_BITS = 21
TT_MASK = (1 << TT_BITS) - 1


def _construir_tabelas_simetria():
    """Gera os 8 mapas de permutação (0..24) para rotações e reflexões 5x5.

    Convenção: novo[i] = antigo[perm[i]] (vale para tabuleiro e para pi).
    """
    indices = np.arange(25, dtype=np.int64).reshape(5, 5)
    mapas = []
    for k in range(4):
        rot = np.rot90(indices, k=k)
        mapas.append(rot.reshape(-1))
        mapas.append(np.fliplr(rot).reshape(-1))
    return np.stack(mapas, axis=0)  # (8, 25)


SIMETRIAS_5X5 = _construir_tabelas_simetria()


def board_rel_to_3ch(board_rel: np.ndarray) -> np.ndarray:
    """Converte tabuleiro(s) RELATIVO(s) (…, 25) em (…, 25, 3): [eu, op, vazio].

    "Relativo" = já multiplicado por quem joga: +1 são as minhas peças, -1 as
    do oponente. Funciona tanto para 1 tabuleiro quanto para um lote.
    """
    eu = (board_rel == 1).astype(np.float32)
    op = (board_rel == -1).astype(np.float32)
    vazio = (board_rel == 0).astype(np.float32)
    return np.stack([eu, op, vazio], axis=-1)


def contar_linhas_fechadas(board_25: np.ndarray):
    p1 = 0
    pm1 = 0
    for i in range(12):
        linha = board_25[COMBOS[i]]
        m = int((linha == 1).sum())
        o = int((linha == -1).sum())
        if m > o:
            p1 += 1
        elif o > m:
            pm1 += 1
    return p1, pm1


class Board5x5Game:
    def get_legal_mask(self, board_25: np.ndarray) -> np.ndarray:
        return (board_25 == 0).astype(np.float32)

    def check_terminal(self, board_25: np.ndarray):
        if np.any(board_25 == 0):
            return False, 0
        p1, pm1 = contar_linhas_fechadas(board_25)
        if p1 > pm1:
            return True, 1
        elif pm1 > p1:
            return True, -1
        return True, 0

    def step(self, board_25: np.ndarray, player: int, action: int):
        nxt = board_25.copy()
        if nxt[action] == 0:
            nxt[action] = player
        done, winner = self.check_terminal(nxt)
        return nxt, -player, done, winner


def valor_do_resultado(winner: int, lado: int) -> float:
    """Resultado REAL da partida na perspectiva de `lado`: +1, 0 ou -1."""
    if winner == 0:
        return 0.0
    return 1.0 if winner == lado else -1.0


# ==============================================================================
# 2. MOTOR HEURÍSTICO / MINIMAX NUMBA
# ==============================================================================
@njit(cache=True)
def resultado_final_numba(board):
    meus = 0
    op = 0
    for i in range(12):
        m = 0
        o = 0
        for j in range(5):
            v = board[COMBOS[i, j]]
            if v == 1:
                m += 1
            elif v == -1:
                o += 1
        if m > o:
            meus += 1
        elif o > m:
            op += 1
    if meus > op:
        return 10000 + (meus - op) * 100
    elif op > meus:
        return -10000 - (op - meus) * 100
    return 0


@njit(cache=True)
def avaliar_numba(board):
    score = 0
    for k in range(10):
        score += board[DIAG_POS[k]]
    empatadas = 0
    for i in range(12):
        m = 0
        o = 0
        for j in range(5):
            v = board[COMBOS[i, j]]
            if v == 1:
                m += 1
            elif v == -1:
                o += 1
        score += TAB[m, o] - TAB[o, m]
        if m == o and m > 0:
            empatadas += 1
    if score == 0 and empatadas % 2 == 1:
        score += 150
    return score


@njit(cache=True)
def pontuar_jogada_numba(board, pos, me):
    score = 0
    for t in range(4):
        i = CELL_COMBOS[pos, t]
        if i < 0:
            break
        m = 0
        o = 0
        vz = 0
        for j in range(5):
            x = board[COMBOS[i, j]]
            if x == me:
                m += 1
            elif x == -me:
                o += 1
            else:
                vz += 1
        if i >= 10:
            score += m
        if o == 0:
            score += (m + 1) * 10
            if m + 1 >= 4:
                score += 200
        if m == 0 and o > 0:
            score += o * 15
            if o >= 3:
                score += 150
        if vz > 0:
            score += 1
    return score


@njit(cache=True)
def gerar_jogadas_numba(board, me, pos_row, sc_row):
    n = 0
    for pos in range(25):
        if board[pos] == 0:
            s = pontuar_jogada_numba(board, pos, me)
            j = n
            while j > 0 and sc_row[j - 1] < s:
                sc_row[j] = sc_row[j - 1]
                pos_row[j] = pos_row[j - 1]
                j -= 1
            sc_row[j] = s
            pos_row[j] = pos
            n += 1
    return n


# [NOVO] SEM cache=True: o numba tem um bug conhecido com funções RECURSIVAS
# (minimax) carregadas do cache em disco quando há mais de uma assinatura
# compilada → segfault ao rodar o script pela 2ª vez. Compilar a cada execução
# custa poucos segundos por processo.
@njit
def minimax_numba(board, depth, nv, is_max, alpha, beta, h, tt, buf, stats):
    stats[0] += 1
    if nv == 0:
        return resultado_final_numba(board)
    if depth == 0:
        return avaliar_numba(board)

    key = h ^ (ZSIDE if is_max else 0)
    idx = key & TT_MASK
    if tt[idx, 0] == key and tt[idx, 1] != 0:
        d = tt[idx, 1]
        if ((d >> 2) & 63) >= depth:
            val = (d >> 8) - 32768
            fl = d & 3
            if fl == 0:
                return val
            elif fl == 1:
                if val > alpha:
                    alpha = val
            else:
                if val < beta:
                    beta = val
            if alpha >= beta:
                return val

    a1 = alpha
    b1 = beta
    me = 1 if is_max else -1
    pz = 0 if is_max else 1
    ply = 25 - nv
    pos_row = buf[ply, 0]
    n = gerar_jogadas_numba(board, me, pos_row, buf[ply, 1])

    best = -INF if is_max else INF
    for k in range(n):
        pos = pos_row[k]
        board[pos] = me
        v = minimax_numba(
            board, depth - 1, nv - 1, not is_max, alpha, beta,
            h ^ ZOB[pos, pz], tt, buf, stats
        )
        board[pos] = 0
        if is_max:
            if v > best:
                best = v
            if best > alpha:
                alpha = best
        else:
            if v < best:
                best = v
            if best < beta:
                beta = best
        if beta <= alpha:
            break

    if best <= a1:
        fl = 2
    elif best >= b1:
        fl = 1
    else:
        fl = 0
    tt[idx, 0] = key
    tt[idx, 1] = ((best + 32768) << 8) | (depth << 2) | fl
    return best


# [NOVO] SEM cache=True: o numba tem um bug conhecido com funções RECURSIVAS
# (minimax) carregadas do cache em disco quando há mais de uma assinatura
# compilada → segfault ao rodar o script pela 2ª vez. Compilar a cada execução
# custa poucos segundos por processo.
@njit
def avaliar_jogada_raiz_numba(board, pos, depth, tt, buf, stats):
    nv = 0
    h = 0
    for i in range(25):
        if board[i] == 0:
            nv += 1
        elif board[i] == 1:
            h ^= ZOB[i, 0]
        else:
            h ^= ZOB[i, 1]
    board[pos] = 1
    h ^= ZOB[pos, 0]
    v = minimax_numba(board, depth - 1, nv - 1, False, -INF, INF, h, tt, buf, stats)
    board[pos] = 0
    return v


# [NOVO] SEM cache=True: o numba tem um bug conhecido com funções RECURSIVAS
# (minimax) carregadas do cache em disco quando há mais de uma assinatura
# compilada → segfault ao rodar o script pela 2ª vez. Compilar a cada execução
# custa poucos segundos por processo.
@njit
def valor_exato_numba(board, tt, buf, stats):
    """Valor EXATO da posição para quem joga (+1 no tabuleiro relativo).

    Busca até o fim (profundidade = casas vazias) com alpha-beta + TT.
    Retorna o placar bruto: > 0 vitória, < 0 derrota, 0 empate.
    """
    nv = 0
    h = 0
    for i in range(25):
        if board[i] == 0:
            nv += 1
        elif board[i] == 1:
            h ^= ZOB[i, 0]
        else:
            h ^= ZOB[i, 1]
    return minimax_numba(board, nv, nv, True, -INF, INF, h, tt, buf, stats)


# [NOVO] SEM cache=True: o numba tem um bug conhecido com funções RECURSIVAS
# (minimax) carregadas do cache em disco quando há mais de uma assinatura
# compilada → segfault ao rodar o script pela 2ª vez. Compilar a cada execução
# custa poucos segundos por processo.
@njit
def resolver_lances_numba(board, tt, buf, stats, out):
    """Valor exato de CADA lance legal (perspectiva de quem joga). Ilegais = -INF."""
    nv = 0
    for i in range(25):
        if board[i] == 0:
            nv += 1
    for p in range(25):
        if board[p] == 0:
            out[p] = avaliar_jogada_raiz_numba(board, p, nv, tt, buf, stats)
        else:
            out[p] = -INF


class SolverFinal:
    """[NOVO — SOLVER DE FINAL DE JOGO]

    Com poucas casas vazias, o jogo pode ser resolvido de forma EXATA pelo
    mesmo minimax da heurística, buscando até o fim. Era isso que dava vantagem
    à heurística: com ≤10 casas vazias ela joga perfeito, enquanto a IA usava
    160 simulações + uma rede que pode errar.

    O solver entra em três lugares:
      1. NA RAIZ (vazias ≤ `vazias_raiz`): a IA não faz MCTS. O `pi` vira a
         distribuição uniforme entre os lances que garantem o melhor resultado
         exato. Esse pi é um alvo de treino PERFEITO para essas posições.
      2. NAS FOLHAS do MCTS (vazias ≤ `vazias_folha`): em vez do value da rede,
         a folha recebe o valor exato (+1/0/-1), como se fosse fim de jogo. Isso
         deixa a busca bem mais precisa a partir do meio do jogo, porque a
         árvore "enxerga" o final de verdade.
      3. Por consequência, nos ALVOS DE VALUE: como os dois lados jogam o final
         de forma perfeita, o resultado da partida é exatamente o valor teórico
         da posição quando ela chegou a ≤10 vazias.

    `vazias_folha` é menor que `vazias_raiz` por custo: numa simulação podem
    aparecer muitas folhas diferentes, e resolver cada uma com 10 vazias deixaria
    o self-play lento. Com 8 vazias, cada folha custa milissegundos ou menos.

    A TT é reaproveitada entre chamadas (mesma lógica da #12): posições já
    resolvidas voltam instantaneamente.
    """

    def __init__(self, vazias_raiz: int = 10, vazias_folha: int = 8):
        self.vazias_raiz = vazias_raiz
        self.vazias_folha = vazias_folha
        self.tt = np.zeros((1 << TT_BITS, 2), dtype=np.int64)
        self.buf = np.zeros((26, 2, 25), dtype=np.int64)
        self.stats = np.zeros(2, dtype=np.int64)
        self._out = np.zeros(25, dtype=np.int64)

    def valor(self, board_rel: np.ndarray) -> float:
        """Resultado exato (+1/0/-1) para quem joga no tabuleiro relativo."""
        b = np.ascontiguousarray(board_rel, dtype=np.int8).copy()
        v = int(valor_exato_numba(b, self.tt, self.buf, self.stats))
        return 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)

    def pi_otimo(self, board_rel: np.ndarray) -> np.ndarray:
        """pi uniforme sobre os lances que garantem o melhor resultado exato."""
        b = np.ascontiguousarray(board_rel, dtype=np.int8).copy()
        resolver_lances_numba(b, self.tt, self.buf, self.stats, self._out)
        legais = b == 0
        sinais = np.where(legais, np.sign(self._out), -2)   # -2 = ilegal
        melhores = sinais == sinais.max()
        pi = melhores.astype(np.float32)
        return pi / pi.sum()


class MotorHeuristico:
    """Guarda a tabela de transposição (TT) e os buffers do minimax.

    [CORREÇÃO #12] O original fazia `tt[:] = 0` a cada lance, zerando 32 MB toda
    vez. Não precisa: cada entrada guarda a chave Zobrist completa (posição +
    lado a jogar) e a profundidade com que foi calculada, então uma entrada
    antiga só é usada se for da MESMA posição e com profundidade suficiente.
    Reaproveitar a TT entre lances deixa a heurística mais rápida e não muda o
    resultado. Resultado exato de fim de jogo também continua válido.
    """

    def __init__(self, max_depth_rapido: int = 3):
        self.tt = np.zeros((1 << TT_BITS, 2), dtype=np.int64)
        self.buf = np.zeros((26, 2, 25), dtype=np.int64)
        self.stats = np.zeros(2, dtype=np.int64)
        self.max_depth_rapido = max_depth_rapido

    def escolher_lance(self, board_25: np.ndarray, player: int) -> int:
        """Retorna o melhor lance para `player` (+1 ou -1).

        [CORREÇÃO #5] O valor heurístico tanh(score/600) não é mais devolvido nem
        usado como alvo de value: o alvo agora é sempre o resultado real.
        """
        visao = (board_25 * player).astype(np.int8)
        vazias = int((visao == 0).sum())
        depth = vazias if vazias <= 10 else min(self.max_depth_rapido, vazias)
        melhor_pos = -1
        melhor_val = -INF
        for p in range(25):
            if visao[p] == 0:
                val = int(avaliar_jogada_raiz_numba(visao, p, depth, self.tt, self.buf, self.stats))
                if val > melhor_val:
                    melhor_val = val
                    melhor_pos = p
        if melhor_pos < 0:
            return int(np.flatnonzero(board_25 == 0)[0])
        return int(melhor_pos)


# ==============================================================================
# 3. DATASET DO .NPZ + ARQUITETURA GNN BIPARTIDA (CASA ↔ LINHA)
# ==============================================================================
class HeuristicNpzDataset(Dataset):
    """Dataset de pré-treino a partir do .npz da heurística.

    [CORREÇÃO #17] O código assume que cada tabuleiro em X está na perspectiva
    de QUEM VAI JOGAR (+1 = peças de quem joga). Se o .npz estiver em
    coordenadas absolutas (+1 = sempre o primeiro jogador), as posições em que
    o segundo jogador está para jogar ficam com as cores trocadas e a rede
    aprende alvos errados. Não dá para corrigir automaticamente sem saber como
    Y foi gerado, então aqui fazemos um diagnóstico e avisamos:
      - perspectiva de quem joga ⇒ (n_meus - n_dele) ∈ {0, -1}
      - absoluto (1º jogador=+1)  ⇒ (n_mais1 - n_menos1) ∈ {0, +1}
    Se aparecer +1 com frequência, o arquivo provavelmente está em absoluto.

    Observação: o alvo de value aqui ainda é tanh(score_heurístico/600). Isso é
    aceitável só como "aquecimento" no pré-treino. No replay buffer, o value é
    sempre o resultado real da partida ([CORREÇÃO #5]).
    """

    def __init__(self, npz_path: str, scale_policy: float = 150.0, scale_value: float = 600.0):
        data = np.load(npz_path)
        raw_x = data["X"].astype(np.int8)
        raw_y = data["Y"].astype(np.float32)

        diff = (raw_x == 1).sum(axis=1) - (raw_x == -1).sum(axis=1)
        frac_mais1 = float((diff == 1).mean())
        frac_invalida = float(((diff < -1) | (diff > 1)).mean())
        if frac_mais1 > 0.01 or frac_invalida > 0.0:
            print(
                f"⚠️ [NPZ] {frac_mais1*100:.1f}% dos tabuleiros têm uma peça +1 a mais "
                f"e {frac_invalida*100:.1f}% têm diferença inválida. O arquivo parece NÃO "
                f"estar na perspectiva de quem joga. Confira como X e Y foram gerados."
            )

        self.boards = torch.tensor(board_rel_to_3ch(raw_x), dtype=torch.float32)

        legal_mask = (raw_x == 0)
        max_legal = np.where(legal_mask, raw_y, -np.inf).max(axis=1, keepdims=True)
        max_legal = np.where(np.isfinite(max_legal), max_legal, 0.0)
        rel_scores = (raw_y - max_legal) / scale_policy
        scaled_moves = np.where(legal_mask, rel_scores, -1e9).astype(np.float32)
        self.policy_target = F.softmax(torch.tensor(scaled_moves), dim=-1)

        best_pos_score = max_legal.squeeze(-1)
        scaled_pos = np.tanh(best_pos_score / scale_value).astype(np.float32)
        self.value_target = torch.tensor(scaled_pos).unsqueeze(-1)

    def __len__(self) -> int:
        return len(self.boards)

    def __getitem__(self, idx: int):
        return self.boards[idx], self.policy_target[idx], self.value_target[idx]


def construir_adjacencia(n: int) -> torch.Tensor:
    """Adjacência (n², n²): 1 se duas casas diferentes dividem linha, coluna ou
    diagonal principal. Cada linha da matriz é normalizada para somar 1."""
    idx = torch.arange(n * n)
    r, c = idx // n, idx % n
    d1 = r == c
    d2 = r + c == n - 1
    adj = (
        (r[:, None] == r[None, :])
        | (c[:, None] == c[None, :])
        | (d1[:, None] & d1[None, :])
        | (d2[:, None] & d2[None, :])
    ).float()
    adj.fill_diagonal_(0)
    return adj / adj.sum(dim=1, keepdim=True)


def marcar_diagonais(n: int) -> torch.Tensor:
    """(n², 1): em quantas diagonais a casa está (0, 0.5 ou 1). Sem isso, centro,
    canto e borda seriam idênticos para a rede num tabuleiro vazio."""
    idx = torch.arange(n * n)
    r, c = idx // n, idx % n
    return ((r == c).float() + (r + c == n - 1).float()).unsqueeze(-1) / 2


class CamadaGrafo(nn.Module):
    """H' = LayerNorm(H + GELU(H·W_eu + (A·H)·W_viz + b))"""

    def __init__(self, hidden: int):
        super().__init__()
        self.eu = nn.Linear(hidden, hidden)                  # a própria casa (+ viés)
        self.vizinhas = nn.Linear(hidden, hidden, bias=False)  # o que veio do grafo
        self.ln = nn.LayerNorm(hidden)

    def forward(self, h, adj):
        msg = torch.matmul(adj, h)  # (B, n², H)
        return self.ln(h + F.gelu(self.eu(h) + self.vizinhas(msg)))


class BoardGNN5x5(nn.Module):
    """GNN só com nós de casa. Nenhum peso depende do tamanho do tabuleiro."""

    def __init__(self, in_channels: int = 3, hidden_dim: int = 64, num_layers: int = 4):
        super().__init__()
        # entrada: a casa (3) + média das vizinhas, A·X (3) + diagonais (1)
        self.entrada = nn.Linear(2 * in_channels + 1, hidden_dim)
        self.camadas = nn.ModuleList([CamadaGrafo(hidden_dim) for _ in range(num_layers)])
        self.policy_head = nn.Linear(hidden_dim, 1)  # "média" dos 64 com pesos treináveis
        self.value_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, 64), nn.GELU(), nn.Linear(64, 1), nn.Tanh()
        )
        self._cache = {}

    def _grafo(self, casas: int, ref: torch.Tensor):
        chave = (casas, ref.device, ref.dtype)
        if chave not in self._cache:
            n = math.isqrt(casas)
            # O 1º forward pode vir do MCTS (inference_mode). Sem sair dele aqui,
            # o tensor guardado quebraria o backward no treino.
            with torch.inference_mode(False):
                self._cache[chave] = (
                    construir_adjacencia(n).to(ref.device, ref.dtype),
                    marcar_diagonais(n).to(ref.device, ref.dtype),
                )
        return self._cache[chave]

    def forward(self, x: torch.Tensor):
        # x: (B, n², 3) com canais [eu, op, vazio]
        adj, diag = self._grafo(x.shape[1], x)
        entrada = torch.cat([x, torch.matmul(adj, x), diag.expand(x.shape[0], -1, -1)], dim=-1)
        h = F.gelu(self.entrada(entrada))
        for camada in self.camadas:
            h = camada(h, adj)

        policy_logits = self.policy_head(h).squeeze(-1)           # (B, n²)
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=-1)  # (B, 2H)
        value = self.value_head(pooled)                            # (B, 1)
        return policy_logits, value


# ==============================================================================
# 4. MCTS COM RUÍDO DE DIRICHLET NA RAIZ + BATCH + VIRTUAL LOSS
# ==============================================================================
class MCTSNode:
    """Nó do MCTS com as estatísticas das ARESTAS em arrays numpy.

    [CORREÇÃO #10] Para conseguir rodar mais simulações (160 em vez de 40) sem
    ficar 4x mais lento, as estatísticas dos filhos ficam em vetores (N, W, P)
    no próprio nó. Assim a seleção PUCT é uma operação vetorizada, sem loop
    Python sobre um dicionário de filhos.

    Convenção de sinal (importante para a [CORREÇÃO #1]):
      W[i] e Q[i] = W[i]/N[i] estão na perspectiva de quem joga NESTE nó (o pai
      da aresta i). Então o pai escolhe simplesmente argmax(Q + U), sem inverter
      o sinal.
    """

    __slots__ = ("acoes", "P", "N", "W", "n_total", "filhos")

    def __init__(self, acoes: np.ndarray, priors: np.ndarray):
        self.acoes = acoes                                # casas legais (int)
        self.P = priors.astype(np.float64)                # prior de cada aresta
        self.N = np.zeros(len(acoes), dtype=np.float64)   # visitas por aresta
        self.W = np.zeros(len(acoes), dtype=np.float64)   # soma de valores (visão do pai)
        self.n_total = 0                                  # visitas do nó
        self.filhos = {}                                  # índice da aresta -> MCTSNode

    def selecionar(self, c_puct: float) -> int:
        q = np.where(self.N > 0, self.W / np.maximum(self.N, 1.0), 0.0)
        u = c_puct * self.P * math.sqrt(max(1, self.n_total)) / (1.0 + self.N)
        return int(np.argmax(q + u))


class BatchedAlphaZeroMCTS:
    def __init__(
        self,
        model: BoardGNN5x5,
        device: torch.device,
        c_puct: float = 1.5,
        num_simulations: int = 160,
        leaf_batch_size: int = 8,
        virtual_loss: float = 1.0,
        dirichlet_alpha: float = 0.3,
        dirichlet_eps: float = 0.25,
        vazias_solver_raiz: int = 10,
        vazias_solver_folha: int = 8,
    ):
        # [NOVO — SOLVER] 0 em `vazias_solver_raiz` desliga o solver por completo
        # (modo "IA pura", usado na avaliação de diagnóstico).
        self.solver = (
            SolverFinal(vazias_solver_raiz, vazias_solver_folha) if vazias_solver_raiz > 0 else None
        )
        self.model = model
        self.device = device
        self.c_puct = c_puct
        self.num_simulations = num_simulations
        self.leaf_batch_size = leaf_batch_size
        self.virtual_loss = virtual_loss
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.game = Board5x5Game()

    @torch.inference_mode()
    def evaluate_batch(self, boards_rel: list[np.ndarray]):
        """Avalia um lote de tabuleiros RELATIVOS (perspectiva de quem joga)."""
        if not boards_rel:
            return [], []
        x_np = board_rel_to_3ch(np.stack(boards_rel, axis=0))
        x = torch.from_numpy(x_np).to(self.device)
        logits, values = self.model(x)
        logits_np = logits.float().cpu().numpy()
        vals_np = values.squeeze(-1).float().cpu().numpy()

        priors_list = []
        for i, b in enumerate(boards_rel):
            legal = b == 0
            masked = np.where(legal, logits_np[i], -np.inf)
            probs = np.exp(masked - masked.max())
            s = probs.sum()
            priors = probs / s if s > 0 else legal / max(1, legal.sum())
            priors_list.append(priors)
        return priors_list, [float(v) for v in vals_np]

    # ------------------------------------------------------------------ #
    # [CORREÇÃO #1] VIRTUAL LOSS COM O SINAL CERTO
    # A ideia do virtual loss é: enquanto uma folha espera avaliação na fila, o
    # caminho até ela fica temporariamente PIOR para quem escolhe, de modo que
    # as próximas simulações do mesmo lote explorem outros caminhos.
    #
    # No original, o pai pontuava o filho com `-child.q_value` e o virtual loss
    # fazia `value_sum -= 1` no filho. Isso baixava o Q do filho, ou seja,
    # AUMENTAVA `-Q` e deixava o caminho mais atraente ("virtual win"). As 8
    # simulações do lote desciam todas pelo mesmo caminho.
    #
    # Aqui W está na perspectiva do pai (ver MCTSNode), então "pior para quem
    # escolhe" é W -= virtual_loss. Se você preferir manter a representação
    # antiga (valor no filho + `-child.q_value`), o equivalente é
    # `value_sum += virtual_loss`.
    # ------------------------------------------------------------------ #
    def _apply_virtual_loss(self, path):
        for node, i in path:
            node.N[i] += 1
            node.W[i] -= self.virtual_loss
            node.n_total += 1

    def _revert_virtual_loss(self, path):
        for node, i in path:
            node.N[i] -= 1
            node.W[i] += self.virtual_loss
            node.n_total -= 1

    @staticmethod
    def _backup(path, leaf_val: float):
        """`leaf_val` está na perspectiva de quem joga NA FOLHA.

        A última aresta pertence ao pai da folha, que é o oponente. Por isso o
        sinal inverte ANTES de somar e de novo a cada nível.
        """
        v = leaf_val
        for node, i in reversed(path):
            v = -v
            node.N[i] += 1
            node.W[i] += v
            node.n_total += 1

    def _flush_pending_leaves(self, pending: list):
        if not pending:
            return
        priors_list, vals_list = self.evaluate_batch([item["board_rel"] for item in pending])
        for item, priors, leaf_val in zip(pending, priors_list, vals_list):
            self._revert_virtual_loss(item["path"])
            pai, i = item["path"][-1]
            acoes = np.flatnonzero(item["board_rel"] == 0)
            pai.filhos[i] = MCTSNode(acoes, priors[acoes])
            self._backup(item["path"], leaf_val)
        pending.clear()

    def _aplicar_ruido_raiz(self, priors: np.ndarray) -> np.ndarray:
        if len(priors) > 1 and self.dirichlet_eps > 0.0:
            ruido = np.random.dirichlet([self.dirichlet_alpha] * len(priors))
            priors = (1.0 - self.dirichlet_eps) * priors + self.dirichlet_eps * ruido
            priors = priors / priors.sum()
        return priors

    def search(self, root_board: np.ndarray, to_play: int, add_root_noise: bool = True) -> np.ndarray:
        self.model.eval()
        acoes_raiz = np.flatnonzero(root_board == 0)
        pi = np.zeros(25, dtype=np.float32)
        if len(acoes_raiz) == 0:
            return pi
        if len(acoes_raiz) == 1:
            pi[acoes_raiz[0]] = 1.0
            return pi

        # [NOVO — SOLVER] Final de jogo: resolve exato em vez de buscar.
        if self.solver is not None and len(acoes_raiz) <= self.solver.vazias_raiz:
            return self.solver.pi_otimo(root_board * to_play)
        usar_solver_folha = self.solver is not None and self.solver.vazias_folha > 0

        priors, _ = self.evaluate_batch([root_board * to_play])
        priors_raiz = priors[0][acoes_raiz]
        if add_root_noise:
            priors_raiz = self._aplicar_ruido_raiz(priors_raiz)
        root = MCTSNode(acoes_raiz, priors_raiz)

        pending = []
        # [CORREÇÃO #2] Conjunto das folhas que já estão na fila de avaliação.
        # Chave = (nó pai, índice da aresta), que identifica a folha de forma única.
        pendentes = set()
        sims = 0

        while sims < self.num_simulations:
            node = root
            board = root_board.copy()
            player = to_play
            path = []
            colisao = False

            while True:
                i = node.selecionar(self.c_puct)
                acao = int(node.acoes[i])
                board[acao] = player
                player = -player
                path.append((node, i))

                done, winner = self.game.check_terminal(board)
                if done:
                    # Fim de jogo: valor exato, sem precisar da rede.
                    self._backup(path, valor_do_resultado(winner, player))
                    sims += 1
                    break

                # [NOVO — SOLVER] Folha com poucas vazias: valor exato, sem rede.
                # Ela é tratada como "terminal" (não expande), igual ao fim de jogo.
                # Visitas repetidas saem quase de graça pela TT do solver.
                if usar_solver_folha and len(node.acoes) - 1 <= self.solver.vazias_folha:
                    self._backup(path, self.solver.valor(board * player))
                    sims += 1
                    break

                filho = node.filhos.get(i)
                if filho is None:
                    chave = (id(node), i)
                    if chave in pendentes:
                        # [CORREÇÃO #2] Essa folha já está na fila deste lote.
                        # No original ela entraria de novo: seria expandida 2x
                        # (o segundo conjunto de filhos sobrescrevia o primeiro)
                        # e teria backup duplicado. Aqui esvaziamos a fila, o que
                        # expande a folha de verdade, e refazemos esta simulação
                        # (sem contá-la). Na próxima descida o nó já tem filhos.
                        colisao = True
                    else:
                        pendentes.add(chave)
                        self._apply_virtual_loss(path)
                        pending.append({"board_rel": board * player, "path": path})
                        sims += 1
                    break
                node = filho

            if colisao or len(pending) >= self.leaf_batch_size:
                self._flush_pending_leaves(pending)
                pendentes.clear()

        self._flush_pending_leaves(pending)

        total = root.N.sum()
        if total > 0:
            pi[root.acoes] = (root.N / total).astype(np.float32)
        return pi


# ==============================================================================
# 5. REPLAY BUFFER (RING BUFFER NUMPY) + AUGMENTATION D4 NA AMOSTRAGEM
# ==============================================================================
class ReplayBuffer:
    """Ring buffer com arrays numpy pré-alocados.

    [CORREÇÃO #11] `deque[i]` é O(n): com 250k itens e 128 amostras por passo,
    a amostragem ficava muito lenta. Arrays numpy permitem indexação
    vetorizada em O(1) por amostra.

    [CORREÇÃO #4] SEM deduplicação por posição. A mesma posição aparece em
    muitos jogos com resultados (z) diferentes e alvos de política (pi) cada vez
    melhores. Guardar só a 1ª ocorrência congelava o alvo do modelo mais fraco e
    aumentava a variância do value. Repetir uma posição comum no buffer é
    desejável: o MSE do value converge para a MÉDIA dos resultados observados,
    que é justamente o valor esperado daquela posição.

    [CORREÇÃO #3] A augmentation D4 é aplicada NA HORA DE AMOSTRAR: cada amostra
    recebe uma das 8 simetrias sorteada. Isso:
      - resolve o bug em que as 8 variantes tinham a mesma assinatura canônica
        e 7 delas eram descartadas como "duplicata";
      - vale igualmente para self-play e jogos contra a heurística (antes o
        self-play não tinha augmentation nenhuma);
      - não gasta 8x de memória. Com 8 cópias por posição, 250k amostras
        guardariam só ~31k posições reais.

    Cada amostra também guarda `peso_pi` ∈ {0, 1}: com 0, a amostra treina só o
    value, não a política ([CORREÇÃO #5]).
    """

    def __init__(self, max_samples: int = 250_000):
        self.max_samples = max_samples
        self.boards = np.zeros((max_samples, 25), dtype=np.int8)   # relativo a quem joga
        self.pis = np.zeros((max_samples, 25), dtype=np.float32)
        self.zs = np.zeros(max_samples, dtype=np.float32)
        self.pesos_pi = np.zeros(max_samples, dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.total_games_added = 0

    def __len__(self):
        return self.size

    def add(self, board_rel: np.ndarray, pi: np.ndarray, z: float, peso_pi: float = 1.0):
        self.boards[self.ptr] = board_rel
        self.pis[self.ptr] = pi
        self.zs[self.ptr] = z
        self.pesos_pi[self.ptr] = peso_pi
        self.ptr = (self.ptr + 1) % self.max_samples
        self.size = min(self.size + 1, self.max_samples)

    def add_game(self, samples: list):
        for board_rel, pi, z, peso in samples:
            self.add(board_rel, pi, z, peso)
        self.total_games_added += 1

    def sample_batch(self, batch_size: int = 128):
        if self.size < batch_size:
            return None
        idxs = np.random.randint(0, self.size, size=batch_size)
        # [CORREÇÃO #3] Uma simetria D4 aleatória por amostra (tabuleiro e pi
        # recebem a MESMA permutação; z e peso não mudam).
        perms = SIMETRIAS_5X5[np.random.randint(0, 8, size=batch_size)]     # (B, 25)
        boards = np.take_along_axis(self.boards[idxs], perms, axis=1)
        pis = np.take_along_axis(self.pis[idxs], perms, axis=1)
        return (
            torch.from_numpy(board_rel_to_3ch(boards)),
            torch.from_numpy(pis),
            torch.from_numpy(self.zs[idxs]).unsqueeze(-1),
            torch.from_numpy(self.pesos_pi[idxs]),
        )

    # [CORREÇÃO #13] Persistência do buffer: antes, ao retomar, o buffer começava
    # vazio e o treino saía sem fazer nada até juntar 128 amostras.
    def salvar(self, path: str):
        tmp = path + ".tmp.npz"
        np.savez_compressed(
            tmp,
            boards=self.boards[: self.size] if self.size < self.max_samples else self.boards,
            pis=self.pis[: self.size] if self.size < self.max_samples else self.pis,
            zs=self.zs[: self.size] if self.size < self.max_samples else self.zs,
            pesos_pi=self.pesos_pi[: self.size] if self.size < self.max_samples else self.pesos_pi,
            meta=np.array([self.ptr, self.size, self.total_games_added], dtype=np.int64),
        )
        os.replace(tmp, path)  # troca atômica: não corrompe se cair no meio

    def carregar(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        d = np.load(path)
        ptr, size, total = (int(v) for v in d["meta"])
        n = min(len(d["zs"]), self.max_samples)
        self.boards[:n] = d["boards"][:n]
        self.pis[:n] = d["pis"][:n]
        self.zs[:n] = d["zs"][:n]
        self.pesos_pi[:n] = d["pesos_pi"][:n]
        self.size = n
        self.ptr = ptr % self.max_samples if n == self.max_samples else n
        self.total_games_added = total
        return True


def escolher_acao_com_temperatura(pi: np.ndarray, temperatura: float) -> int:
    legais = np.flatnonzero(pi > 0)
    if len(legais) == 0:
        return 0
    if temperatura <= 1e-4:
        return int(legais[np.argmax(pi[legais])])
    probs = pi[legais].astype(np.float64) ** (1.0 / temperatura)
    s = probs.sum()
    if s <= 0 or not np.isfinite(s):
        return int(legais[np.argmax(pi[legais])])
    return int(np.random.choice(legais, p=probs / s))


def registrar_resultado_contra_heuristica(
    winner: int, lado_ia: int, hist_ia: list, hist_heur: list, replay_buffer: ReplayBuffer
) -> int:
    """Converte uma partida IA × heurística em amostras de treino.

    [CORREÇÃO #5] Regras novas:
      - O alvo de value é SEMPRE o resultado real da partida, com o sinal de
        cada lado: quem ganhou recebe +1 nas suas posições, quem perdeu recebe -1,
        empate é 0. O original só gravava posições do lado vencedor (ou alvos
        `val_heur` positivos), então a rede aprendia que "toda posição é ≥ 0".
        Ele também misturava a avaliação heurística tanh(score/600) com o
        resultado da partida no mesmo head.
      - As posições do PERDEDOR entram só como alvo de VALUE (peso_pi = 0). Não
        queremos imitar os lances de quem perdeu, mas queremos que a rede
        aprenda que aquelas posições são ruins.
      - Empate: os dois lados entram com política e value 0 (mesmo critério do
        original).
    """
    z_ia = valor_do_resultado(winner, lado_ia)
    z_heur = -z_ia
    peso_ia = 0.0 if z_ia < 0 else 1.0
    peso_heur = 0.0 if z_heur < 0 else 1.0

    amostras = [(b, pi, z_ia, peso_ia) for b, pi in hist_ia]
    amostras += [(b, pi, z_heur, peso_heur) for b, pi in hist_heur]
    replay_buffer.add_game(amostras)
    return len(amostras)


def jogar_ia_vs_heuristica(
    mcts: BatchedAlphaZeroMCTS,
    heur: MotorHeuristico,
    lado_ia: int,
    add_root_noise: bool,
    temp: float,
    temp_moves: int,
    abertura: list[int] | None = None,
):
    """Joga UMA partida completa IA × heurística. Nunca corta no meio.

    [CORREÇÃO #16] O original interrompia a partida quando a meta de lances era
    atingida. Aí `winner` ficava 0 e a partida virava "empate" no buffer.

    `abertura`: lances iniciais forçados (usados na avaliação, [CORREÇÃO #9]).
    Eles não entram no histórico de treino.
    """
    game = mcts.game
    board = np.zeros(25, dtype=np.int8)
    player = 1
    winner = 0
    hist_ia, hist_heur = [], []
    n_lances = 0

    for acao in (abertura or []):
        board, player, done, winner = game.step(board, player, acao)
        n_lances += 1

    move_idx = 0
    while True:
        done, winner = game.check_terminal(board)
        if done:
            break
        if player == lado_ia:
            pi = mcts.search(board, player, add_root_noise=add_root_noise)
            hist_ia.append(((board * player).astype(np.int8), pi))
            if move_idx < temp_moves and temp > 0:
                action = escolher_acao_com_temperatura(pi, temp)
            else:
                action = int(np.argmax(pi))
        else:
            action = heur.escolher_lance(board, player)
            pi_heur = np.zeros(25, dtype=np.float32)
            pi_heur[action] = 1.0
            hist_heur.append(((board * player).astype(np.int8), pi_heur))
        board, player, done, winner = game.step(board, player, action)
        n_lances += 1
        move_idx += 1
    return winner, hist_ia, hist_heur, n_lances


def play_self_play_game(mcts: BatchedAlphaZeroMCTS, temp_range=(0.5, 1.1), temp_moves: int = 8):
    """Uma partida de self-play. Retorna amostras (board_rel, pi, z, peso_pi).

    [CORREÇÃO #8] Não calcula mais "assinatura da partida": nenhuma partida é
    rejeitada por ser repetida. Linhas de jogo frequentes são justamente as
    mais importantes de aprender bem, e a diversidade já vem do Dirichlet e da
    temperatura.
    """
    game = mcts.game
    board = np.zeros(25, dtype=np.int8)
    player = 1
    winner = 0
    history = []
    temperatura_jogo = float(np.random.uniform(*temp_range))

    for move_idx in range(25):
        done, winner = game.check_terminal(board)
        if done:
            break
        pi = mcts.search(board, player, add_root_noise=True)
        history.append(((board * player).astype(np.int8), pi, player))
        if move_idx < temp_moves:
            action = escolher_acao_com_temperatura(pi, temperatura_jogo)
        else:
            action = int(np.argmax(pi))
        board, player, done, winner = game.step(board, player, action)
        if done:
            break

    return [(b, pi, valor_do_resultado(winner, p), 1.0) for b, pi, p in history]


def worker_self_play(args):
    """Gera `n_jogos` partidas de self-play num processo separado (CPU)."""
    state_dict, n_jogos, mcts_cfg, temp_range, temp_moves, seed = args

    # [CORREÇÃO #6] Semente própria por tarefa. Com fork (Linux), todos os
    # processos herdavam o MESMO estado do np.random e jogavam partidas
    # idênticas (que depois eram descartadas como duplicatas). A semente vem do
    # processo principal e é misturada com os.urandom, então cada tarefa é
    # diferente mesmo se o pool reaproveitar o processo.
    seed = (int(seed) ^ int.from_bytes(os.urandom(4), "little")) % (2**32)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch.set_num_threads(1)
    device = torch.device("cpu")
    model = BoardGNN5x5()
    model.load_state_dict(state_dict)
    model.eval()
    mcts = BatchedAlphaZeroMCTS(model=model, device=device, **mcts_cfg)
    return [play_self_play_game(mcts, temp_range, temp_moves) for _ in range(n_jogos)]


# ==============================================================================
# 6. AVALIAÇÃO E TREINO CONTRA A HEURÍSTICA
# ==============================================================================
def intervalo_wilson(sucessos: float, n: int, z: float = 1.96):
    """Intervalo de confiança de 95% (Wilson) para uma proporção."""
    if n == 0:
        return 0.0, 1.0
    p = sucessos / n
    den = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / den
    margem = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centro - margem), min(1.0, centro + margem)


def gerar_aberturas(n: int, seed: int = 2026, lances: tuple[int, int] = (1, 2)) -> list[list[int]]:
    """[NOVO — ABERTURAS FIXAS] Sempre as MESMAS `n` aberturas (semente fixa).

    Antes, cada avaliação sorteava aberturas novas, então o mesmo modelo dava
    75% numa e 81% na outra. Com aberturas fixas e jogo determinístico, o mesmo
    modelo dá sempre o mesmo placar, e qualquer diferença entre ciclos é mudança
    REAL do modelo.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        k = int(rng.integers(lances[0], lances[1] + 1))
        out.append([int(a) for a in rng.choice(25, size=k, replace=False)])
    return out


_CACHE_BASELINE = {}


def baseline_heuristica_vs_heuristica(aberturas: list[list[int]]):
    """[NOVO — LINHA DE BASE] Heurística × ela mesma, nas mesmas aberturas.

    Responde à pergunta "perder ~40% jogando em segundo é ruim ou é o normal
    deste jogo?". Se a heurística também perde isso jogando em segundo contra
    ela mesma, a IA já está no nível dela naquele lado. Calculado uma vez e
    guardado em cache (a heurística não muda entre ciclos).
    """
    chave = tuple(tuple(a) for a in aberturas)
    if chave in _CACHE_BASELINE:
        return _CACHE_BASELINE[chave]
    game = Board5x5Game()
    heur = MotorHeuristico()
    v1 = emp = v2 = 0  # vitórias de quem começa / empates / vitórias do segundo
    for abertura in aberturas:
        board = np.zeros(25, dtype=np.int8)
        player = 1
        winner = 0
        for a in abertura:
            board, player, _, winner = game.step(board, player, a)
        while True:
            done, winner = game.check_terminal(board)
            if done:
                break
            board, player, _, winner = game.step(board, player, heur.escolher_lance(board, player))
        if winner == 1:
            v1 += 1
        elif winner == -1:
            v2 += 1
        else:
            emp += 1
    _CACHE_BASELINE[chave] = (v1, emp, v2)
    return v1, emp, v2


def avaliar_contra_heuristica(
    model: BoardGNN5x5,
    device: torch.device,
    mcts_cfg: dict,
    n_aberturas: int = 50,
    heur: MotorHeuristico | None = None,
    diagnostico: bool = False,
):
    """Avaliação principal (com solver) + opcionalmente o diagnóstico completo.

    Com `diagnostico=True`, também imprime:
      - a LINHA DE BASE heurística × heurística nas mesmas aberturas;
      - o placar da IA PURA (sem solver), que mostra quanto do resultado vem da
        rede e quanto vem do solver no final de jogo.
    """
    aberturas = gerar_aberturas(n_aberturas)
    if diagnostico:
        v1, e, v2 = baseline_heuristica_vs_heuristica(aberturas)
        print(f"   [base heur×heur] quem começa: {v1}V - {e}E - {v2}D (em {len(aberturas)} aberturas)")
        cfg_pura = dict(mcts_cfg, vazias_solver_raiz=0)
        print("   --- IA pura (sem solver) ---")
        _avaliar_uma_config(model, device, cfg_pura, aberturas, heur, rotulo="IA pura")
        print("   --- IA com solver de final ---")
    return _avaliar_uma_config(model, device, mcts_cfg, aberturas, heur, rotulo="com solver")


def _avaliar_uma_config(
    model: BoardGNN5x5,
    device: torch.device,
    mcts_cfg: dict,
    aberturas: list[list[int]],
    heur: MotorHeuristico | None,
    rotulo: str,
):
    """Mede a força REAL da IA contra a heurística.

    [CORREÇÃO #9] Mudanças em relação ao original:
      - Sem ruído de Dirichlet e com temperatura 0. Antes media-se uma IA
        "bêbada", não a força de verdade.
      - Os jogos de avaliação NÃO entram no treino. Avaliar e treinar com os
        mesmos jogos contamina a medida.
      - Como os dois lados ficam determinísticos, sem variação só existiriam 2
        partidas distintas. Por isso cada partida começa com 1–2 lances
        aleatórios ("abertura"), e cada abertura é jogada DUAS vezes, com a IA
        de cada lado (pareamento). Isso cancela a vantagem/desvantagem da
        abertura sorteada. As aberturas agora são FIXAS (ver `gerar_aberturas`).
      - Mais jogos por padrão (50 aberturas × 2 = 100) e intervalo de confiança
        impresso. Com 60 jogos a margem era de ±13 p.p.; com 100 é ~±10 p.p.
    """
    cfg = dict(mcts_cfg, dirichlet_eps=0.0)
    mcts = BatchedAlphaZeroMCTS(model=model, device=device, **cfg)
    heur = heur or MotorHeuristico()

    resumo = {"ia_comeca": [0, 0, 0], "heur_comeca": [0, 0, 0]}  # [V, E, D] da IA
    for abertura in aberturas:
        for lado_ia, chave in [(1, "ia_comeca"), (-1, "heur_comeca")]:
            winner, _, _, _ = jogar_ia_vs_heuristica(
                mcts, heur, lado_ia, add_root_noise=False, temp=0.0, temp_moves=0, abertura=abertura
            )
            r = valor_do_resultado(winner, lado_ia)
            resumo[chave][0 if r > 0 else (1 if r == 0 else 2)] += 1

    for chave, (v, e, d) in resumo.items():
        print(f"   [{chave}] IA V: {v} | Emp: {e} | Heur V: {d}")
    tot_v = sum(r[0] for r in resumo.values())
    tot_e = sum(r[1] for r in resumo.values())
    tot_d = sum(r[2] for r in resumo.values())
    n = tot_v + tot_e + tot_d
    taxa_v = tot_v / max(1, n)
    taxa_ve = (tot_v + tot_e) / max(1, n)
    lo, hi = intervalo_wilson(tot_v + tot_e, n)
    print(
        f"⚔️ Placar vs Heurística [{rotulo}] ({n} jogos, sem ruído): IA {tot_v}V - {tot_e}E - {tot_d}D | "
        f"{taxa_v*100:.1f}% vitórias | {taxa_ve*100:.1f}% V+E (IC95%: {lo*100:.0f}–{hi*100:.0f}%)"
    )
    return taxa_v, taxa_ve, resumo


def treinar_em_lances_vs_heuristica(
    model: BoardGNN5x5,
    optimizer,
    device: torch.device,
    replay_buffer: ReplayBuffer,
    mcts_cfg: dict,
    meta_lances_bloco: int = 3000,
    max_blocos: int = 3,
    limiar_liberacao_self_play: float = 0.50,
    n_aberturas_check: int = 50,
    taxa_ve_conhecida: float | None = None,
    steps_treino: int = 600,
) -> tuple[float, float]:
    """Treina contra a heurística até V+E >= limiar ou esgotar os blocos.

    [CORREÇÃO #15] O laço agora é "avalia → (se não passou) gera + treina →
    avalia de novo". O último bloco treinado também é avaliado. No original, a
    taxa devolvida era a de ANTES do treino do último bloco.

    `taxa_ve_conhecida`: se o chamador acabou de avaliar (guarda pós-self-play),
    pula a primeira avaliação para não repetir 100 jogos à toa.
    """
    heur = MotorHeuristico()
    taxa_v, taxa_ve = 0.0, 0.0

    for bloco in range(max_blocos + 1):
        if bloco == 0 and taxa_ve_conhecida is not None:
            taxa_ve = taxa_ve_conhecida
        else:
            taxa_v, taxa_ve, _ = avaliar_contra_heuristica(
                model, device, mcts_cfg, n_aberturas=n_aberturas_check, heur=heur
            )
        if taxa_ve >= limiar_liberacao_self_play:
            print(f"🎯 Performance liberada para self-play ({taxa_ve*100:.1f}% V+E >= {limiar_liberacao_self_play*100:.0f}%).")
            break
        if bloco == max_blocos:
            break

        print(
            f"🛠️ [Bloco Heurística {bloco+1}/{max_blocos}] V+E em {taxa_ve*100:.1f}% "
            f"(< {limiar_liberacao_self_play*100:.0f}%). Gerando ~{meta_lances_bloco} lances vs Heurística..."
        )
        mcts = BatchedAlphaZeroMCTS(model=model, device=device, **mcts_cfg)
        lances_feitos = 0
        total_salvos = 0
        n_partida = 0
        while lances_feitos < meta_lances_bloco:
            # [CORREÇÃO #16] Lado alternado pelo número da PARTIDA, não por
            # `lances_feitos // 25` (que só funcionava porque toda partida tinha
            # exatamente 25 lances e 3000 era múltiplo de 25).
            lado_ia = 1 if n_partida % 2 == 0 else -1
            n_partida += 1
            temp = float(np.random.uniform(0.4, 0.9))
            winner, hist_ia, hist_heur, n_lances = jogar_ia_vs_heuristica(
                mcts, heur, lado_ia, add_root_noise=True, temp=temp, temp_moves=6
            )
            lances_feitos += n_lances
            total_salvos += registrar_resultado_contra_heuristica(
                winner, lado_ia, hist_ia, hist_heur, replay_buffer
            )

        loss_bloco = train_from_buffer(model, replay_buffer, optimizer, device, steps=steps_treino)
        print(
            f"📉 [Bloco Heurística {bloco+1}] {n_partida} partidas / {lances_feitos} lances | "
            f"Amostras adicionadas: {total_salvos} | Loss: {loss_bloco:.4f}"
        )

    return taxa_v, taxa_ve


# ==============================================================================
# 7. LOSS, TREINO, LR E CHECKPOINTS
# ==============================================================================
def compute_loss(policy_logits, value_pred, target_pi, target_v, legal_mask, peso_pi=None):
    """Loss = CE(política) ponderada + MSE(value).

    [CORREÇÃO #18] Os logits de casas OCUPADAS são mascarados antes da
    log_softmax. No original, a rede gastava capacidade empurrando para baixo
    lances que nunca podem acontecer, e o gradiente da política ficava diluído.

    [CORREÇÃO #5] `peso_pi` (0 ou 1 por amostra) desliga o termo de política
    nas posições do perdedor contra a heurística: elas treinam só o value.
    """
    logits = policy_logits.masked_fill(legal_mask <= 0, -1e9)
    log_probs = F.log_softmax(logits, dim=-1)
    ce = -(target_pi * log_probs).sum(dim=-1)                       # (B,)
    if peso_pi is None:
        policy_loss = ce.mean()
    else:
        policy_loss = (ce * peso_pi).sum() / peso_pi.sum().clamp(min=1.0)
    value_loss = F.mse_loss(value_pred, target_v)
    return policy_loss + value_loss, policy_loss.item(), value_loss.item()


def train_from_buffer(model, replay_buffer: ReplayBuffer, optimizer, device, steps: int = 1200, batch_size: int = 128):
    model.train()
    losses = []
    for _ in range(steps):
        batch = replay_buffer.sample_batch(batch_size)
        if batch is None:
            break
        boards, target_pi, target_v, peso_pi = [t.to(device) for t in batch]
        optimizer.zero_grad(set_to_none=True)
        logits, val = model(boards)
        loss, _, _ = compute_loss(logits, val, target_pi, target_v, boards[..., 2], peso_pi)
        loss.backward()
        # [CORREÇÃO #19] clip de gradiente: protege contra picos ao trocar a
        # distribuição dos dados (heurística → self-play).
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    model.eval()
    return float(np.mean(losses)) if losses else 0.0


def ajustar_lr(optimizer, ciclo: int, ciclos_totais: int, lr_max: float = 1e-3, lr_min: float = 1e-4) -> float:
    """[CORREÇÃO #19] Agenda cosseno por ciclo, de lr_max (ciclo 1) até lr_min
    (último ciclo). O original usava 1e-3 constante, e no fim do treino isso
    fica alto demais para refinar."""
    t = (ciclo - 1) / max(1, ciclos_totais - 1)
    lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * t))
    for g in optimizer.param_groups:
        g["lr"] = lr
    return lr


def salvar_estado(path, model, optimizer, ciclo, total_games_added, extra=None):
    payload = {
        "ciclo": ciclo,
        "arquitetura": VERSAO_ARQUITETURA,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "total_games_added": total_games_added,
    }
    if extra:
        payload.update(extra)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _numero_ciclo_checkpoint(caminho: str) -> int:
    m = re.search(r"checkpoint_adj_ciclo_(\d+)\.pt$", os.path.basename(caminho))
    return int(m.group(1)) if m else -1


def _carregar_se_compativel(caminho, model, optimizer, device) -> dict | None:
    """[CORREÇÃO #13] Só carrega checkpoints da mesma arquitetura. Os do script
    antigo (GNN com adjacência) são ignorados com aviso, sem quebrar."""
    dados = torch.load(caminho, map_location=device, weights_only=False)
    if dados.get("arquitetura") != VERSAO_ARQUITETURA:
        print(f"⚠️ Ignorando {os.path.basename(caminho)}: arquitetura diferente ({dados.get('arquitetura', 'antiga')}).")
        return None
    model.load_state_dict(dados["model_state"])
    optimizer.load_state_dict(dados["optimizer_state"])
    return dados


def retomar_estado_existente(model, optimizer, device, replay_buffer: ReplayBuffer, buffer_path: str):
    """[CORREÇÃO #13] Retoma modelo + otimizador + REPLAY BUFFER.

    O `checkpoint_parcial.pt` do original foi removido: ele era salvo mas nunca
    lido. Sem a regra de "jogos únicos" (#8) não há mais estado parcial útil a
    guardar no meio do self-play.
    """
    candidatos = sorted(
        glob.glob(os.path.join(PASTA_SAIDA, "checkpoint_adj_ciclo_*.pt")),
        key=_numero_ciclo_checkpoint,
    )
    for ckpt in reversed(candidatos):
        dados = _carregar_se_compativel(ckpt, model, optimizer, device)
        if dados is None:
            continue
        ciclo_salvo = int(dados.get("ciclo", _numero_ciclo_checkpoint(ckpt)))
        if replay_buffer.carregar(buffer_path):
            print(f"💾 Replay buffer restaurado: {len(replay_buffer)} amostras.")
        else:
            print("⚠️ Replay buffer não encontrado: o treino recomeça com o buffer vazio.")
        replay_buffer.total_games_added = max(replay_buffer.total_games_added, dados.get("total_games_added", 0))
        print(f"🔄 Continuando de {ckpt} (ciclo salvo: {ciclo_salvo} -> próximo: {ciclo_salvo + 1})")
        return ciclo_salvo + 1, True, dados.get("ultima_taxa_ve")

    pretreino_ckpt = os.path.join(PASTA_SAIDA, "checkpoint_adj_pretreino.pt")
    if os.path.exists(pretreino_ckpt) and _carregar_se_compativel(pretreino_ckpt, model, optimizer, device):
        print(f"🔄 Continuando do pré-treino salvo em {pretreino_ckpt} (iniciando no Ciclo 1)")
        return 1, True, None

    return 1, False, None


# ==============================================================================
# 8. LOOP PRINCIPAL
# ==============================================================================
def pretreinar_npz(model, optimizer, device, npz_path: str, epocas: int = 15):
    print(f"📊 Pré-treinando a GNN de adjacência em {npz_path}...")
    dataset = HeuristicNpzDataset(npz_path, scale_policy=150.0, scale_value=600.0)
    loader = DataLoader(dataset, batch_size=128, shuffle=True)
    for epoch in range(1, epocas + 1):
        model.train()
        ep_loss = 0.0
        for b_x, b_pi, b_v in loader:
            b_x, b_pi, b_v = b_x.to(device), b_pi.to(device), b_v.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, val = model(b_x)
            loss, _, _ = compute_loss(logits, val, b_pi, b_v, b_x[..., 2])  # [CORREÇÃO #18]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += loss.item()
        if epoch in (1, 5, 10, epocas):
            print(f"[Pré-treino NPZ] Época {epoch}/{epocas} - Loss: {ep_loss / max(1, len(loader)):.4f}")
    model.eval()
    salvar_estado(os.path.join(PASTA_SAIDA, "checkpoint_adj_pretreino.pt"), model, optimizer, ciclo=0, total_games_added=0)


def gerar_self_play(model, device, replay, mcts_cfg, n_jogos, temp_range, temp_moves, num_workers, jogos_por_tarefa=25):
    """Gera `n_jogos` partidas de self-play e coloca todas no buffer.

    [CORREÇÃO #8/#14] Sem meta de "jogos únicos" e sem mandar o conjunto
    `assinaturas_globais` (que crescia a cada ciclo) serializado para cada
    tarefa. Cada tarefa recebe só os pesos, a config e uma semente.
    """
    t0 = time.perf_counter()
    amostras = 0
    if num_workers > 1:
        pesos_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        sementes = np.random.randint(0, 2**31 - 1, size=math.ceil(n_jogos / jogos_por_tarefa))
        tarefas = []
        restantes = n_jogos
        for s in sementes:
            n = min(jogos_por_tarefa, restantes)
            restantes -= n
            tarefas.append((pesos_cpu, n, mcts_cfg, temp_range, temp_moves, int(s)))
        feitos = 0
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futuros = [executor.submit(worker_self_play, t) for t in tarefas]
            for fut in as_completed(futuros):
                for jogo in fut.result():
                    replay.add_game(jogo)
                    amostras += len(jogo)
                    feitos += 1
                if feitos % 250 < jogos_por_tarefa:
                    print(f"   self-play: {feitos}/{n_jogos} jogos ({time.perf_counter() - t0:.0f}s)")
    else:
        mcts = BatchedAlphaZeroMCTS(model=model, device=device, **mcts_cfg)
        for g in range(1, n_jogos + 1):
            jogo = play_self_play_game(mcts, temp_range, temp_moves)
            replay.add_game(jogo)
            amostras += len(jogo)
            if g % 250 == 0:
                print(f"   self-play: {g}/{n_jogos} jogos ({time.perf_counter() - t0:.0f}s)")
    return amostras


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = max(1, (os.cpu_count() or 4) - 1) if device.type == "cpu" else 1
    print(f"🖥️ Dispositivo: {device} | Workers CPU: {num_workers} | Pasta: {PASTA_SAIDA}")

    np.random.seed(int.from_bytes(os.urandom(4), "little"))

    model = BoardGNN5x5(in_channels=3, hidden_dim=64, num_layers=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    replay = ReplayBuffer(max_samples=250_000)
    buffer_path = os.path.join(PASTA_SAIDA, "replay_buffer_adj.npz")

    ciclo_inicial, retomou, ultima_taxa_ve = retomar_estado_existente(model, optimizer, device, replay, buffer_path)

    npz_path = os.path.join(str(BASE_DIR), "tabela_treino_completa_25.npz")  # só leitura
    if not os.path.exists(npz_path) and os.path.exists("tabela_treino_completa_25.npz"):
        npz_path = "tabela_treino_completa_25.npz"
    if not retomou and os.path.exists(npz_path):
        pretreinar_npz(model, optimizer, device, npz_path)

    # [CORREÇÃO #10] 160 simulações em vez de 40. Com até 25 lances legais e 40
    # simulações, muitos filhos nem eram visitados e o `pi` virava praticamente
    # o prior + ruído, com pouco sinal de melhoria para a política. Se ficar
    # lento demais na sua máquina, 100 já é bem melhor que 40.
    mcts_cfg = {
        "c_puct": 1.5,
        "num_simulations": 160,
        "leaf_batch_size": 8,
        "virtual_loss": 1.0,
        "dirichlet_alpha": 0.3,
        "dirichlet_eps": 0.25,
        # [NOVO — SOLVER] Final exato: na raiz com ≤10 vazias, nas folhas com ≤8.
        "vazias_solver_raiz": 10,
        "vazias_solver_folha": 8,
    }
    # Com 4x mais simulações por lance, 2000 jogos por ciclo custam mais ou
    # menos o mesmo que os 5000 de antes, e todos entram no buffer (#8).
    jogos_self_play_por_ciclo = 2000
    temp_range = (0.5, 1.1)
    temp_moves = 8
    ciclos_totais = 10
    limiar_liberacao_self_play = 0.50  # libera self-play quando V+E >= 50%
    n_aberturas_check = 50             # 100 jogos por avaliação (#9)

    for ciclo in range(ciclo_inicial, ciclos_totais + 1):
        t_inicio_ciclo = time.perf_counter()
        lr = ajustar_lr(optimizer, ciclo, ciclos_totais)
        print(f"\n=== Ciclo {ciclo}/{ciclos_totais} | lr={lr:.2e} | buffer={len(replay)} ===")

        # 1) Treina contra a heurística até atingir o limiar (ou esgotar blocos).
        # [NOVO] Se a guarda do ciclo anterior já mediu ESTE modelo (mesmos pesos,
        # mesmas aberturas fixas), reaproveita o placar em vez de jogar 100
        # partidas de novo para obter o mesmo número.
        _, taxa_ve = treinar_em_lances_vs_heuristica(
            model, optimizer, device, replay, mcts_cfg,
            meta_lances_bloco=3000, max_blocos=3,
            limiar_liberacao_self_play=limiar_liberacao_self_play,
            n_aberturas_check=n_aberturas_check,
            taxa_ve_conhecida=ultima_taxa_ve,
        )
        ultima_taxa_ve = None

        # 2) Self-play só se passou do limiar
        if taxa_ve < limiar_liberacao_self_play:
            print(f"⏸️ [Ciclo {ciclo}] Self-play bloqueado (V+E: {taxa_ve*100:.1f}%). Foco mantido na heurística.")
        else:
            print(f"🎮 [Ciclo {ciclo}] Self-play liberado | Meta: {jogos_self_play_por_ciclo} jogos...")
            amostras = gerar_self_play(
                model, device, replay, mcts_cfg, jogos_self_play_por_ciclo, temp_range, temp_moves, num_workers
            )
            avg_loss = train_from_buffer(model, replay, optimizer, device, steps=1200, batch_size=128)
            print(f"📉 [Ciclo {ciclo}] Self-play: +{amostras} amostras | Loss média: {avg_loss:.4f} | Checando guarda...")

            # Guarda pós-self-play: se a força cair, reforça contra a heurística.
            # [CORREÇÃO #9] avaliação sem ruído e fora do treino.
            # [NOVO] diagnostico=True: também mostra a base heur×heur e a IA pura.
            _, taxa_ve_pos, _ = avaliar_contra_heuristica(
                model, device, mcts_cfg, n_aberturas=n_aberturas_check, diagnostico=True
            )
            if taxa_ve_pos >= limiar_liberacao_self_play:
                ultima_taxa_ve = taxa_ve_pos   # vale para o início do próximo ciclo
            else:
                print(f"⚠️ [Ciclo {ciclo}] Performance caiu após self-play ({taxa_ve_pos*100:.1f}%). Reforçando...")
                treinar_em_lances_vs_heuristica(
                    model, optimizer, device, replay, mcts_cfg,
                    meta_lances_bloco=3000, max_blocos=2,
                    limiar_liberacao_self_play=limiar_liberacao_self_play,
                    n_aberturas_check=n_aberturas_check,
                    taxa_ve_conhecida=taxa_ve_pos,
                )

        # 3) Checkpoint do modelo + replay buffer [CORREÇÃO #13]
        ckpt_path = os.path.join(PASTA_SAIDA, f"checkpoint_adj_ciclo_{ciclo}.pt")
        salvar_estado(
            ckpt_path, model, optimizer, ciclo=ciclo, total_games_added=replay.total_games_added,
            extra={"ultima_taxa_ve": ultima_taxa_ve},
        )
        replay.salvar(buffer_path)
        print(
            f"✅ Ciclo {ciclo} finalizado em {time.perf_counter() - t_inicio_ciclo:.1f}s | "
            f"Buffer: {len(replay)} amostras | Salvo: {ckpt_path}"
        )


if __name__ == "__main__":
    main()