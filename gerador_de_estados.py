
import sys
from itertools import permutations
import numpy as np

N = 5
PROFUNDIDADE = int(sys.argv[1]) if len(sys.argv) > 1 else 5    # nº de meios-lances = nº de colunas
SAIDA = f"aberturas_{PROFUNDIDADE}_lances.csv"


# ---------------------------------------------------------------------------
# As 32 simetrias do jogo (não só as 8 de rotação/reflexão): qualquer
# permutação das casas que leva linhas em linhas, colunas em colunas e
# as duas diagonais nelas mesmas deixa a posição equivalente.
# ---------------------------------------------------------------------------
def simetrias():
    perms = []
    for p in permutations(range(N)):
        if all(p[N - 1 - i] == N - 1 - p[i] for i in range(N)):
            for espelha in (False, True):
                for transpoe in (False, True):
                    perm = []
                    for r in range(N):
                        for c in range(N):
                            a, d = p[r], p[N - 1 - c if espelha else c]
                            if transpoe:
                                a, d = d, a
                            perm.append(a * N + d)
                    perms.append(perm)
    return np.unique(np.array(perms), axis=0)

SIM = simetrias()                                   # (32, 25)
POT3 = 3 ** np.arange(N * N, dtype=np.int64)        # para transformar um tabuleiro num número

# conferência: cada simetria precisa levar o conjunto de linhas nele mesmo
LINHAS = [[r * N + c for c in range(N)] for r in range(N)] \
       + [[r * N + c for r in range(N)] for c in range(N)] \
       + [[i * (N + 1) for i in range(N)], [(N - 1) + i * (N - 1) for i in range(N)]]
_conj = {frozenset(l) for l in LINHAS}
assert all({frozenset(int(s[i]) for i in l) for l in LINHAS} == _conj for s in SIM)


def chave_canonica(board):
    """Menor 'número' do tabuleiro entre as 32 versões equivalentes dele."""
    versoes = board[SIM] + 1                 # (32, 25) com valores 0, 1, 2
    return int((versoes @ POT3).min())


def gerar_aberturas():
    board = np.zeros(N * N, dtype=np.int8)
    encontradas = {}                          # chave canônica -> caminho (lista de casas)
    caminho = []

    def recursao(jogador, profundidade):
        if profundidade == PROFUNDIDADE:
            chave = chave_canonica(board)
            if chave not in encontradas:
                encontradas[chave] = list(caminho)
            return
        for pos in range(N * N):
            if board[pos] != 0:
                continue
            board[pos] = jogador
            caminho.append(pos)
            recursao(-jogador, profundidade + 1)
            caminho.pop()
            board[pos] = 0

    recursao(1, 0)
    return list(encontradas.values())


def embaralhar_ordem(caminho, rng):
    """Mesmo tabuleiro final, mas sorteia qual peça de cada jogador veio primeiro."""
    a = list(rng.permutation(caminho[0::2]))   # casas do 1º jogador
    b = list(rng.permutation(caminho[1::2]))   # casas do 2º jogador
    saida = []
    for k in range(len(a)):
        saida.append(int(a[k]))
        if k < len(b):
            saida.append(int(b[k]))
    return saida


if __name__ == "__main__":
    caminhos = gerar_aberturas()
    rng = np.random.default_rng(0)            # semente fixa: o arquivo sai igual toda vez
    caminhos = [embaralhar_ordem(c, rng) for c in caminhos]
    print("Aberturas únicas:", len(caminhos))

    dados = np.array(caminhos, dtype=np.int8)
    cab = ",".join(f"j{i + 1}" for i in range(PROFUNDIDADE))
    np.savetxt(SAIDA, dados, fmt="%d", delimiter=",", header=cab, comments="")
    print("Arquivo salvo:", SAIDA)