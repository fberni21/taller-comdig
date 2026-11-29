"""Utilidades compartidas para los gráficos del apartado F.

- Lectura de los resultados simulados (out.csv, generado por src/run.sh).
- Expresiones teóricas de Pe y Pb para M-FSK coherente y M-QAM cuadrada
  con etiquetamiento de Gray, en función de Eb/N0.

Solo depende de numpy y matplotlib (no hace falta scipy).
"""
import csv
from math import erfc, log2, sqrt
from pathlib import Path

import numpy as np

# Rutas relativas a la raíz del repo, sin importar desde dónde se ejecute
REPO_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = REPO_ROOT / 'out.csv'
IMG_DIR = REPO_ROOT / 'informe' / 'img'

# Órdenes simulados por cada modulación (ver src/run.sh)
ORDERS = {'FSK': [2, 4, 8, 16], 'QAM': [4, 16]}


# --------------------------------------------------------------------------
# Lectura de datos simulados
# --------------------------------------------------------------------------
def load_results(path=CSV_PATH):
    """Devuelve un dict {(scheme, M, coded): {'ebn0', 'pb', 'pe'}}.

    Cada valor es un arreglo ordenado por Eb/N0 (dB).
    """
    rows = {}
    with open(path, newline='') as f:
        for r in csv.DictReader(f, skipinitialspace=True):
            key = (r['scheme'], int(r['order']),
                   r['channelcode'].strip() == 'true')
            rows.setdefault(key, []).append(
                (float(r['ebn0']), float(r['ber']), float(r['perr_sym'])))

    results = {}
    for key, vals in rows.items():
        vals.sort()
        arr = np.array(vals)
        results[key] = {'ebn0': arr[:, 0], 'pb': arr[:, 1], 'pe': arr[:, 2]}
    return results


# --------------------------------------------------------------------------
# Funciones auxiliares
# --------------------------------------------------------------------------
def db2lin(x_db):
    return 10 ** (np.asarray(x_db, dtype=float) / 10)


def qfunc(x):
    """Q(x) = P(N(0,1) > x), vectorizada."""
    return 0.5 * np.vectorize(erfc)(np.asarray(x, dtype=float) / sqrt(2))


# np.trapz pasó a llamarse np.trapezoid en numpy 2.x
_trapz = getattr(np, 'trapezoid', None) or np.trapz


def _phi(x):
    return np.exp(-x**2 / 2) / sqrt(2 * np.pi)


# --------------------------------------------------------------------------
# Probabilidad de error de símbolo teórica
# --------------------------------------------------------------------------
def pe_fsk(M, ebn0_db):
    """Pe exacta de M-FSK coherente (señales ortogonales), detección ML.

    Pc = ∫ φ(y - sqrt(2·Es/N0)) · Φ(y)^(M-1) dy ,  Pe = 1 - Pc
    con Es = log2(M)·Eb. La integral se resuelve numéricamente.
    """
    k = log2(M)
    y = np.linspace(-10, 20, 30001)
    Phi = 1 - qfunc(y)
    pe = []
    for g in db2lin(ebn0_db):
        a = sqrt(2 * k * g)
        pc = _trapz(_phi(y - a) * Phi**(M - 1), y)
        pe.append(1 - pc)
    return np.clip(np.array(pe), 0, 1)


def pe_qam(M, ebn0_db):
    """Pe exacta de M-QAM cuadrada (M = 4, 16, ...).

    P_sqrtM = 2(1 - 1/sqrt(M)) · Q( sqrt(3·k·Eb / ((M-1)·N0)) )
    Pe = 1 - (1 - P_sqrtM)^2
    """
    k = log2(M)
    g = db2lin(ebn0_db)
    p = 2 * (1 - 1 / sqrt(M)) * qfunc(np.sqrt(3 * k * g / (M - 1)))
    return 1 - (1 - p)**2


# --------------------------------------------------------------------------
# Probabilidad de error de bit teórica
# --------------------------------------------------------------------------
def pb_fsk(M, ebn0_db):
    """Pb de M-FSK ortogonal: Pb = M / (2(M-1)) · Pe (relación exacta)."""
    return M / (2 * (M - 1)) * pe_fsk(M, ebn0_db)


def pb_qam(M, ebn0_db):
    """Pb exacta de M-QAM cuadrada con Gray, para M = 4 y M = 16."""
    g = db2lin(ebn0_db)
    if M == 4:
        return qfunc(np.sqrt(2 * g))
    if M == 16:
        x = np.sqrt(4 * g / 5)
        return (3 * qfunc(x) + 2 * qfunc(3 * x) - qfunc(5 * x)) / 4
    raise ValueError('pb_qam implementada solo para M = 4 y M = 16')


PE_THEORY = {'FSK': pe_fsk, 'QAM': pe_qam}
PB_THEORY = {'FSK': pb_fsk, 'QAM': pb_qam}


# --------------------------------------------------------------------------
# Codificación de canal
# --------------------------------------------------------------------------
# Código lineal de bloques (n, k) = (15, 11) indicado por la cátedra
CODE_N, CODE_K = 15, 11
CODE_RATE = CODE_K / CODE_N


def coded_ebn0_db(ebn0_db, rate=CODE_RATE):
    """Ec/N0 [dB] por bit de canal, con Ec = Eb·k/n.

    Con codificación, la energía de cada bit transmitido por el canal es
    menor que la del bit de información: Ec/N0 = (k/n)·Eb/N0.
    """
    return np.asarray(ebn0_db, dtype=float) + 10 * np.log10(rate)


# Matriz P de la generadora sistemática G = [P | I_11] (ver src/main.py)
CODE_P = np.array([[1, 1, 0, 1],
                   [1, 0, 1, 1],
                   [1, 0, 0, 1],
                   [0, 1, 1, 1],
                   [1, 1, 1, 0],
                   [0, 0, 1, 0],
                   [0, 1, 0, 0],
                   [1, 0, 0, 0],
                   [1, 1, 0, 0],
                   [0, 1, 1, 0],
                   [0, 0, 0, 1]])


def _info_error_weights():
    """Coeficientes A_w para la Pb teórica a la salida del decodificador.

    Se recorren los 2^15 patrones de error posibles. Para cada uno se aplica
    el mismo decodificador por síndrome que src/channel_decoder.py (líder
    de coset = primer patrón de menor peso con ese síndrome) y se cuentan
    los bits de información que quedan errados. A_w acumula ese conteo
    para todos los patrones de peso w.
    """
    from itertools import combinations, product

    n, r = CODE_N, CODE_N - CODE_K
    H = np.concatenate((np.eye(r, dtype=int), CODE_P.T), axis=1)

    # Tabla de síndromes, construida igual que en ChannelDecoder
    leaders = {}
    for w in range(n + 1):
        for pos in combinations(range(n), w):
            e = np.zeros(n, dtype=int)
            e[list(pos)] = 1
            leaders.setdefault(tuple(H @ e % 2), e)
        if len(leaders) == 2**r:
            break

    patterns = np.array(list(product([0, 1], repeat=n)))
    syndromes = patterns @ H.T % 2
    A = np.zeros(n + 1)
    for e, s in zip(patterns, syndromes):
        residual = (e + leaders[tuple(s)]) % 2
        A[e.sum()] += residual[r:].sum()   # bits de información: [r:]
    return A


_A_W = None


def pb_decoded(p):
    """Pb teórica de los bits de información tras decodificar.

    Supone errores de bit de canal independientes con probabilidad p:
        Pb = (1/k) · Σ_w A_w · p^w · (1-p)^(n-w)
    """
    global _A_W
    if _A_W is None:
        _A_W = _info_error_weights()
    p = np.asarray(p, dtype=float)
    n = CODE_N
    return sum(_A_W[w] * p**w * (1 - p)**(n - w)
               for w in range(n + 1)) / CODE_K
