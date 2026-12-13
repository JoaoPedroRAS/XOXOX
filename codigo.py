import time
import numpy as np
from numba import njit

# --------------------------------------------------------------------------
# 1. CONSTANTES E ESTRUTURAS DO SEU MOTOR ORIGINAL
# --------------------------------------------------------------------------
INF = 10**9

COMBOS = np.array(
    [[r * 5 + c for c in range(5)] for r in range(5)]
    + [[r * 5 + c for r in range(5)] for c in range(5)]
    + [[i * 6 for i in range(5)],          # "agmsy"
       [4 + i * 4 for i in range(5)]],     # "eimqu"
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

_rng = np.random.default_rng(12345)
ZOB = _rng.integers(1, 2**62, size=(25, 2), dtype=np.int64)
ZSIDE = int(_rng.integers(1, 2**62))

TT_BITS = 21
TT_MASK = (1 << TT_BITS) - 1

def novo_tt():
    return np.zeros((1 << TT_BITS, 2), dtype=np.int64)

def novo_buffer():
    return np.zeros((26, 2, 25), dtype=np.int64)

# --------------------------------------------------------------------------
# 2. FUNÇÕES NUMBA DE AVALIAÇÃO E MINIMAX
# --------------------------------------------------------------------------
@njit(cache=True)
def resultado_final(board):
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
def avaliar(board):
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
def pontuar_jogada(board, pos, me):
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
def gerar_jogadas(board, me, pos_row, sc_row):
    n = 0
    for pos in range(25):
        if board[pos] == 0:
            s = pontuar_jogada(board, pos, me)
            j = n
            while j > 0 and sc_row[j - 1] < s:
                sc_row[j] = sc_row[j - 1]
                pos_row[j] = pos_row[j - 1]
                j -= 1
            sc_row[j] = s
            pos_row[j] = pos
            n += 1
    return n

@njit(cache=True)
def minimax(board, depth, nv, is_max, alpha, beta, h, tt, buf, stats):
    stats[0] += 1
    if nv == 0:
        return resultado_final(board)
    if depth == 0:
        return avaliar(board)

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
    n = gerar_jogadas(board, me, pos_row, buf[ply, 1])

    best = -INF if is_max else INF
    for k in range(n):
        pos = pos_row[k]
        board[pos] = me
        v = minimax(board, depth - 1, nv - 1, not is_max, alpha, beta,
                    h ^ ZOB[pos, pz], tt, buf, stats)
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

@njit(cache=True)
def avaliar_jogada_raiz(board, pos, depth, tt, buf, stats):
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
    v = minimax(board, depth - 1, nv - 1, False, -INF, INF, h, tt, buf, stats)
    board[pos] = 0
    return v


# --------------------------------------------------------------------------
# 3. GERADOR COMPLETO ATÉ O LANCE 25 COM MÉTRICAS DE TEMPO E ETA
# --------------------------------------------------------------------------
def gerar_tabela_heuristica_completa():
    profundidade_abertura = 5
    arquivo_csv = f"aberturas_{profundidade_abertura}_lances.csv"
    
    print(f"Lendo aberturas de {arquivo_csv}...")
    try:
        dados_csv = np.loadtxt(arquivo_csv, delimiter=",", dtype=np.int8, skiprows=1)
    except Exception as e:
        print(f"Erro ao carregar CSV: {e}. Certifique-se de que gerou o arquivo.")
        return

    tt = novo_tt()
    buf = novo_buffer()
    stats = np.zeros(2, dtype=np.int64)

    X_tabuleiros = []
    Y_valores = []

    total_linhas = len(dados_csv)
    print(f"Total de caminhos carregados: {total_linhas}. Iniciando processamento até o lance 25...")

    tempos_ultimos = []  # Memória deslizante para calcular a média de tempo recente
    t_inicio_geral = time.perf_counter()

    for idx, caminho in enumerate(dados_csv):
        t_inicio_linha = time.perf_counter()
        
        board = np.zeros(25, dtype=np.int8)
        jogador_atual = 1

        # Percorre a linha inteira até o fim do jogo (25 lances)
        for num_lance, pos_lance in enumerate(caminho, start=1):
            if pos_lance < 0:
                break

            vazias = int((board == 0).sum())
            depth_busca = vazias if vazias <= 17 else 6

            valores_casas = np.zeros(25, dtype=np.float32)

            if jogador_atual == 1:
                tt[:] = 0
                for p in range(25):
                    if board[p] == 0:
                        valores_casas[p] = avaliar_jogada_raiz(board, p, depth_busca, tt, buf, stats)
                    else:
                        valores_casas[p] = -99999

                X_tabuleiros.append(board.copy())
                Y_valores.append(valores_casas)

            board[pos_lance] = jogador_atual
            jogador_atual = -jogador_atual

        # Calcula o tempo gasto nesta linha
        t_fim_linha = time.perf_counter()
        duracao_linha = t_fim_linha - t_inicio_linha
        tempos_ultimos.append(duracao_linha)
        if len(tempos_ultimos) > 50:  # Mantém uma janela dos últimos 50 registros
            tempos_ultimos.pop(0)

        # Mostra o progresso e o ETA a cada 50 linhas processadas
        if (idx + 1) % 50 == 0 or (idx + 1) == total_linhas:
            media_recente = sum(tempos_ultimos) / len(tempos_ultimos)
            linhas_restantes = total_linhas - (idx + 1)
            segundos_restantes = linhas_restantes * media_recente
            
            min_restantes = int(segundos_restantes // 60)
            seg_restantes = int(segundos_restantes % 60)
            
            print(f"Progresso: [{idx + 1}/{total_linhas}] ({((idx + 1) / total_linhas) * 100:.1f}%) | "
                  f"Tempo médio/linha: {media_recente:.3f}s | "
                  f"Tempo restante estimado: ~{min_restantes}m {seg_restantes}s")

    # Converte os resultados acumulados para arrays finais
    X = np.array(X_tabuleiros, dtype=np.int8)
    Y = np.array(Y_valores, dtype=np.float32)

    arquivo_saida = "tabela_treino_completa_25.npz"
    np.savez_compressed(arquivo_saida, X=X, Y=Y)
    
    t_total = time.perf_counter() - t_inicio_geral
    print("\n" + "="*50)
    print("✅ Processamento completo concluído com sucesso!")
    print(f"Total de posições mapeadas: {X.shape[0]}")
    print(f"Tempo total decorrido: {t_total:.2f} segundos ({t_total/60:.2f} minutos)")
    print(f"Arquivo salvo em: {arquivo_saida}")
    print("="*50)

if __name__ == "__main__":
    gerar_tabela_heuristica_completa()