# ==============================================================================
# JOGAR CONTRA A IA — Jogo 5x5 (maioria nas 12 linhas) — ARQUIVO ÚNICO
# ==============================================================================
# Este arquivo é AUTOCONTIDO: ele embute a rede (BoardGNN5x5), o MCTS
# (BatchedAlphaZeroMCTS) e o minimax numba exatamente como estão no script de
# treino. NÃO depende mais de importar "treino_gnn_5x5" — então não existe
# mais o problema de o módulo ser procurado em outra pasta ou ter duas cópias
# divergentes.
#
# Único requisito: o arquivo "checkpoint_gnn_ciclo_10.pt" na mesma pasta
# deste script (ou na pasta de onde você rodar o comando).
#
# Requisitos: numpy, numba, torch (e tkinter, que já vem com o Python do Windows)
#
# Correções mantidas da versão anterior da interface:
#   [4] Cliques durante o "pensando" da IA são bloqueados.
#   [5] torch.load com weights_only=False (necessário no PyTorch >= 2.6).
#   [6] update_idletasks() antes de calcular, para o status "pensando..." aparecer.
#   [+] Barra de status mostra a avaliação da rede (chance estimada da IA).
#   [-] REMOVIDO: NOME_MODULO_TREINO / __import__ do script de treino.
# ==============================================================================

import math
import os
import sys
import time
import tkinter as tk
from tkinter import messagebox

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit

# ------------------------------------------------------------------------------
# Configuração
# ------------------------------------------------------------------------------
CAMINHO_PESOS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "checkpoint_gnn_ciclo_10.pt"
)
if not os.path.exists(CAMINHO_PESOS):
    # fallback: pasta de onde o script foi rodado
    _alt = os.path.join(os.getcwd(), "checkpoint_gnn_ciclo_10.pt")
    if os.path.exists(_alt):
        CAMINHO_PESOS = _alt

NOME_ARQUIVO = "checkpoint_gnn_ciclo_10.pt"   # só usado nas mensagens de erro

SIMULACOES_MCTS = 400        # mais que no treino (160): aqui não há pressa
ULTIMO_LANCE_MCTS = 15       # MCTS até o lance 15; do 16 em diante, minimax exato

VERSAO_ARQUITETURA = "adjacencia_casa_v1"

DEVICE = torch.device("cpu")
torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))


def nome_casa(pos: int) -> str:
    return chr(97 + pos).upper()


# ==============================================================================
# 1. REGRAS DO JOGO 5x5 (copiado do treino)
# ==============================================================================
INF = 10**9

COMBOS = np.array(
    [[r * 5 + c for c in range(5)] for r in range(5)]
    + [[r * 5 + c for r in range(5)] for c in range(5)]
    + [[i * 6 for i in range(5)], [4 + i * 4 for i in range(5)]],
    dtype=np.int64,
)

DIAG_POS = np.concatenate([COMBOS[10], COMBOS[11]])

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
    if winner == 0:
        return 0.0
    return 1.0 if winner == lado else -1.0


def board_rel_to_3ch(board_rel: np.ndarray) -> np.ndarray:
    """Tabuleiro(s) RELATIVO(S) (…, 25) -> (…, 25, 3): [eu, op, vazio]."""
    eu = (board_rel == 1).astype(np.float32)
    op = (board_rel == -1).astype(np.float32)
    vazio = (board_rel == 0).astype(np.float32)
    return np.stack([eu, op, vazio], axis=-1)


# ==============================================================================
# 2. MOTOR HEURÍSTICO / MINIMAX NUMBA (copiado do treino, sem cache nas recursivas)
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


# SEM cache=True: bug do numba com funções recursivas carregadas do cache.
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


@njit
def valor_exato_numba(board, tt, buf, stats):
    """Valor EXATO da posição para quem joga (+1 no tabuleiro relativo)."""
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
    """Solver de final de jogo (idêntico ao do treino)."""

    def __init__(self, vazias_raiz: int = 10, vazias_folha: int = 8):
        self.vazias_raiz = vazias_raiz
        self.vazias_folha = vazias_folha
        self.tt = np.zeros((1 << TT_BITS, 2), dtype=np.int64)
        self.buf = np.zeros((26, 2, 25), dtype=np.int64)
        self.stats = np.zeros(2, dtype=np.int64)
        self._out = np.zeros(25, dtype=np.int64)

    def valor(self, board_rel: np.ndarray) -> float:
        b = np.ascontiguousarray(board_rel, dtype=np.int8).copy()
        v = int(valor_exato_numba(b, self.tt, self.buf, self.stats))
        return 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)

    def pi_otimo(self, board_rel: np.ndarray) -> np.ndarray:
        b = np.ascontiguousarray(board_rel, dtype=np.int8).copy()
        resolver_lances_numba(b, self.tt, self.buf, self.stats, self._out)
        legais = b == 0
        sinais = np.where(legais, np.sign(self._out), -2)
        melhores = sinais == sinais.max()
        pi = melhores.astype(np.float32)
        return pi / pi.sum()


# ==============================================================================
# 3. REDE GNN DE ADJACÊNCIA (copiada do treino)
# ==============================================================================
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

    def __init__(self, in_channels: int = 3, hidden_dim: int = 64, num_layers: int = 4,
                 usar_diagonais: bool = True):
        super().__init__()
        self.usar_diagonais = usar_diagonais
        # entrada: a casa (3) + média das vizinhas, A·X (3) + diagonais (1)
        self.entrada = nn.Linear(2 * in_channels + int(usar_diagonais), hidden_dim)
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
        partes = [x, torch.matmul(adj, x)]
        if self.usar_diagonais:
            partes.append(diag.expand(x.shape[0], -1, -1))
        entrada = torch.cat(partes, dim=-1)
        h = F.gelu(self.entrada(entrada))
        for camada in self.camadas:
            h = camada(h, adj)

        policy_logits = self.policy_head(h).squeeze(-1)           # (B, n²)
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=-1)  # (B, 2H)
        value = self.value_head(pooled)                            # (B, 1)
        return policy_logits, value


# ==============================================================================
# 4. MCTS (copiado do treino)
# ==============================================================================
class MCTSNode:
    __slots__ = ("acoes", "P", "N", "W", "n_total", "filhos")

    def __init__(self, acoes: np.ndarray, priors: np.ndarray):
        self.acoes = acoes
        self.P = priors.astype(np.float64)
        self.N = np.zeros(len(acoes), dtype=np.float64)
        self.W = np.zeros(len(acoes), dtype=np.float64)
        self.n_total = 0
        self.filhos = {}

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
    def evaluate_batch(self, boards_rel: list):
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

        if self.solver is not None and len(acoes_raiz) <= self.solver.vazias_raiz:
            return self.solver.pi_otimo(root_board * to_play)
        usar_solver_folha = self.solver is not None and self.solver.vazias_folha > 0

        priors, _ = self.evaluate_batch([root_board * to_play])
        priors_raiz = priors[0][acoes_raiz]
        if add_root_noise:
            priors_raiz = self._aplicar_ruido_raiz(priors_raiz)
        root = MCTSNode(acoes_raiz, priors_raiz)

        pending = []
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
                    self._backup(path, valor_do_resultado(winner, player))
                    sims += 1
                    break

                if usar_solver_folha and len(node.acoes) - 1 <= self.solver.vazias_folha:
                    self._backup(path, self.solver.valor(board * player))
                    sims += 1
                    break

                filho = node.filhos.get(i)
                if filho is None:
                    chave = (id(node), i)
                    if chave in pendentes:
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
# 5. MOTOR DA IA DA INTERFACE
# Convenção do tabuleiro: 0 = vazio, +1 = IA (O), -1 = humano (X).
# ==============================================================================
class MotorIA:
    def __init__(self, caminho_pesos: str = CAMINHO_PESOS, simulacoes: int = SIMULACOES_MCTS):
        self.carregou_pesos = False
        if os.path.exists(caminho_pesos):
            ckpt = torch.load(caminho_pesos, map_location=DEVICE, weights_only=False)
            if ckpt.get("arquitetura") != VERSAO_ARQUITETURA:
                raise SystemExit(
                    f"O checkpoint {caminho_pesos} é de outra arquitetura "
                    f"({ckpt.get('arquitetura', 'antiga')}). Use um checkpoint do treino atual."
                )
            # o tamanho da rede é lido do próprio checkpoint
            pesos = ckpt["model_state"]
            largura, n_entrada = pesos["entrada.weight"].shape
            camadas = len({k.split(".")[1] for k in pesos if k.startswith("camadas.")})
            self.model = BoardGNN5x5(
                hidden_dim=largura, num_layers=camadas, usar_diagonais=(n_entrada == 7)
            ).to(DEVICE)
            self.model.load_state_dict(pesos)
            print(f"🧠 Rede: {camadas} camadas de {largura}")
            self.carregou_pesos = True
            print(f"✅ Pesos carregados: {caminho_pesos} (ciclo {ckpt.get('ciclo', '?')})")
        else:
            raise SystemExit(
                f"Não achei '{NOME_ARQUIVO}'.\n"
                f"Procurei em: {os.path.dirname(os.path.abspath(__file__))} e em {os.getcwd()}.\n"
                f"Coloque o checkpoint '{NOME_ARQUIVO}' na mesma pasta deste script."
            )
        self.model.eval()

        base = dict(
            c_puct=1.5, num_simulations=simulacoes, leaf_batch_size=8,
            virtual_loss=1.0, dirichlet_alpha=0.3,
            dirichlet_eps=0.0,                 # sem ruído: a IA joga a sério
        )
        # Modo 1 — "rede pura": nenhum solver.
        self.mcts_puro = BatchedAlphaZeroMCTS(
            self.model, DEVICE, **base, vazias_solver_raiz=0, vazias_solver_folha=0
        )
        # Modo 2 — MCTS igual ao do treino (folhas com ≤8 vazias resolvidas exato).
        self.mcts_treino = BatchedAlphaZeroMCTS(
            self.model, DEVICE, **base, vazias_solver_raiz=10, vazias_solver_folha=8
        )
        # Minimax exato (mesma TT reaproveitada entre lances)
        self.tt = np.zeros((1 << TT_BITS, 2), dtype=np.int64)
        self.buf = np.zeros((26, 2, 25), dtype=np.int64)
        self.stats = np.zeros(2, dtype=np.int64)

    # -------------------------------------------------------------- #
    def avaliacao_rede(self, board: np.ndarray) -> float:
        """Value da rede para a IA (+1), em [-1, 1]."""
        _, vals = self.mcts_puro.evaluate_batch([board.astype(np.int8)])
        return vals[0]

    def lance_mcts(self, board: np.ndarray, mcts, verbose: bool = True) -> int:
        pi = mcts.search(board.astype(np.int8), to_play=1, add_root_noise=False)
        pos = int(np.argmax(pi))
        if verbose:
            top = np.argsort(-pi)[:3]
            resumo = " | ".join(f"{nome_casa(int(p))}: {pi[p]*100:.0f}%" for p in top if pi[p] > 0)
            print(f"🌲 [MCTS {mcts.num_simulations} sims] -> [{nome_casa(pos)}]   visitas: {resumo}")
        return pos

    def lance_minimax_exato(self, board: np.ndarray, verbose: bool = True) -> int:
        """Resolve até o fim do jogo (profundidade = casas vazias) com poda alfa-beta."""
        b = board.astype(np.int8).copy()
        vazias = int((b == 0).sum())
        melhor_val, melhor_pos = -INF, None
        for pos in np.flatnonzero(b == 0):
            self.stats[0] = 0
            val = int(avaliar_jogada_raiz_numba(b, int(pos), vazias, self.tt, self.buf, self.stats))
            if verbose:
                print(f"   [Minimax fim] [{nome_casa(int(pos))}] -> Score={val} | Nós={int(self.stats[0])}")
            if val > melhor_val:
                melhor_val, melhor_pos = val, int(pos)
        if verbose:
            res = "vitória" if melhor_val > 0 else ("derrota" if melhor_val < 0 else "empate")
            print(f"✅ Minimax exato escolheu [{nome_casa(melhor_pos)}] (Score={melhor_val} → {res} garantido(a))")
        return melhor_pos

    def decidir(self, board: np.ndarray, estrategia: str):
        """Retorna (pos, descrição da etapa)."""
        vazias = int((board == 0).sum())
        num_lance = 25 - vazias + 1
        if estrategia == "mcts_ate_fim":
            return self.lance_mcts(board, self.mcts_puro), f"Rede pura (lance {num_lance})"
        if num_lance <= ULTIMO_LANCE_MCTS:
            return self.lance_mcts(board, self.mcts_treino), f"MCTS (lance {num_lance} ≤ {ULTIMO_LANCE_MCTS})"
        return self.lance_minimax_exato(board), f"Minimax exato (lance {num_lance})"

    def aquecer(self):
        """Compila o numba e aquece a rede antes de abrir a janela."""
        b = np.zeros(25, dtype=np.int8)
        b[:16] = np.array([1, -1] * 8, dtype=np.int8)
        self.lance_minimax_exato(b, verbose=False)
        self.mcts_treino.search(np.zeros(25, dtype=np.int8), 1, add_root_noise=False)


# ==============================================================================
# 6. Interface gráfica
# ==============================================================================
def main():
    print("Carregando rede e compilando o motor...")
    motor = MotorIA()
    motor.aquecer()

    board = np.zeros(25, dtype=np.int8)
    botoes = {}
    estado = {"quem_comeca": "HUMANO", "encerrado": False, "ia_pensando": False}

    janela = tk.Tk()
    janela.title(f"Jogo 5x5 - IA de adjacência (MCTS {SIMULACOES_MCTS} sims)")

    estrategia_var = tk.StringVar(value="mcts_minimax_fim")

    def calcular_placar():
        cx = co = 0
        for i in range(12):
            linha = board[COMBOS[i]]
            n_o, n_x = int((linha == 1).sum()), int((linha == -1).sum())
            if n_x > n_o:
                cx += 1
            elif n_o > n_x:
                co += 1
        return cx, co

    def texto_avaliacao():
        v = motor.avaliacao_rede(board)
        return f"Rede acha: IA {(v + 1) / 2 * 100:.0f}%"

    def verificar_fim_de_jogo():
        if (board == 0).any():
            return False
        estado["encerrado"] = True
        cx, co = calcular_placar()
        if cx > co:
            res = f"X (você) ganhou!\nLinhas - X: {cx} | O: {co}"
        elif co > cx:
            res = f"O (IA) ganhou!\nLinhas - X: {cx} | O: {co}"
        else:
            res = f"Empate!\nLinhas - X: {cx} | O: {co}"
        lbl_status.config(text=f"Fim de jogo | X: {cx} x O: {co}")
        messagebox.showinfo("Fim de Jogo", res)
        return True

    def posicionar_peca(pos, valor_peca):
        board[pos] = valor_peca
        simbolo = "O" if valor_peca == 1 else "X"
        cor = "red" if valor_peca == 1 else "blue"
        botoes[pos].config(text=simbolo, state="disabled", disabledforeground=cor)

    def executar_turno_ia():
        if estado["encerrado"] or not (board == 0).any():
            estado["ia_pensando"] = False
            verificar_fim_de_jogo()
            return
        t0 = time.perf_counter()
        pos, etapa = motor.decidir(board, estrategia_var.get())
        dt = time.perf_counter() - t0
        posicionar_peca(pos, 1)
        estado["ia_pensando"] = False
        if not verificar_fim_de_jogo():
            lbl_status.config(text=f"Sua vez (X) | IA: {etapa} em {dt:.2f}s | {texto_avaliacao()}")

    def iniciar_turno_ia():
        estado["ia_pensando"] = True
        lbl_status.config(text="IA pensando...")
        janela.update_idletasks()
        janela.after(50, executar_turno_ia)

    def ao_clicar(pos):
        if estado["encerrado"] or estado["ia_pensando"] or board[pos] != 0:
            return
        posicionar_peca(pos, -1)
        if not verificar_fim_de_jogo():
            iniciar_turno_ia()

    def reiniciar_jogo(quem_comeca=None):
        if estado["ia_pensando"]:
            return
        if quem_comeca is not None:
            estado["quem_comeca"] = quem_comeca
        board[:] = 0
        estado["encerrado"] = False
        for b in botoes.values():
            b.config(text="", state="normal")
        if estado["quem_comeca"] == "IA":
            iniciar_turno_ia()
        else:
            lbl_status.config(text="Sua vez (X)")

    # --- Controles ---
    frame_controle = tk.Frame(janela)
    frame_controle.pack(pady=6)
    tk.Label(frame_controle, text="Reiniciar / Quem começa:", font=("Arial", 10, "bold")).grid(
        row=0, column=0, columnspan=2, pady=2
    )
    tk.Button(frame_controle, text="Humano Começa (X)", font=("Arial", 10),
              command=lambda: reiniciar_jogo("HUMANO")).grid(row=1, column=0, padx=5)
    tk.Button(frame_controle, text="IA Começa (O)", font=("Arial", 10),
              command=lambda: reiniciar_jogo("IA")).grid(row=1, column=1, padx=5)

    frame_estrategia = tk.LabelFrame(janela, text="Estratégia da IA", font=("Arial", 10, "bold"), padx=10, pady=6)
    frame_estrategia.pack(pady=4)
    tk.Radiobutton(frame_estrategia, text="1) Rede pura até o último lance (sem solver)",
                   variable=estrategia_var, value="mcts_ate_fim", font=("Arial", 10)).pack(anchor="w", pady=2)
    tk.Radiobutton(frame_estrategia,
                   text=f"2) MCTS até o lance {ULTIMO_LANCE_MCTS} → Minimax exato até o fim",
                   variable=estrategia_var, value="mcts_minimax_fim", font=("Arial", 10)).pack(anchor="w", pady=2)

    lbl_status = tk.Label(janela, text="Sua vez (X)", font=("Arial", 11, "bold"))
    lbl_status.pack(pady=8)

    frame_tabuleiro = tk.Frame(janela)
    frame_tabuleiro.pack(pady=8)
    for pos in range(25):
        btn = tk.Button(frame_tabuleiro, text="", font=("Arial", 16, "bold"), width=4, height=2,
                        command=lambda p=pos: ao_clicar(p))
        btn.grid(row=pos // 5, column=pos % 5, padx=3, pady=3)
        botoes[pos] = btn

    janela.mainloop()


if __name__ == "__main__":
    main()