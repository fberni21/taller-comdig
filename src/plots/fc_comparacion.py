"""Informe F.c — Comparación M-QAM (eficiente en ancho de banda) vs
M-FSK (eficiente en energía) al crecer M.

Genera dos figuras:
  1) informe/img/Pb_comparacion.png
     Pb teórica y simulada de FSK y QAM en un mismo gráfico.
  2) informe/img/plano_eficiencia.png
     Plano eficiencia espectral R/B vs Eb/N0 requerida para Pb = 1e-5,
     junto con el límite de Shannon.

Convenciones de ancho de banda (pasabanda, pulsos de Nyquist ideales):
  - M-QAM:  B = 1/Ts            ->  R/B = log2(M)
  - M-FSK coherente, separación mínima 1/(2Ts):
            B = M/(2Ts)         ->  R/B = 2·log2(M)/M

Uso (desde la raíz del repo):
    python src/plots/fc_comparacion.py
"""
import matplotlib.pyplot as plt
import numpy as np

from common import IMG_DIR, ORDERS, PB_THEORY, load_results

PB_TARGET = 1e-5
LINESTYLE = {'FSK': '-', 'QAM': '--'}
MARKER = {'FSK': 'o', 'QAM': 's'}
# Mismo color para el mismo M en ambas modulaciones
COLOR = {2: 'C0', 4: 'C1', 8: 'C2', 16: 'C3'}


def spectral_efficiency(scheme, M):
    k = np.log2(M)
    return k if scheme == 'QAM' else 2 * k / M


def required_ebn0(scheme, M, target=PB_TARGET):
    """Eb/N0 [dB] teórica para alcanzar Pb = target (búsqueda en grilla)."""
    x = np.linspace(0, 25, 25001)
    pb = PB_THEORY[scheme](M, x)
    return x[np.argmax(pb < target)]


# --------------------------------------------------------------------------
# Figura 1: Pb de FSK y QAM superpuestas
# --------------------------------------------------------------------------
def plot_pb_comparison(results):
    ebn0_fine = np.linspace(0, 10, 201)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))

    for scheme in ORDERS:
        for M in ORDERS[scheme]:
            c = COLOR[M]
            ax.semilogy(ebn0_fine, PB_THEORY[scheme](M, ebn0_fine),
                        LINESTYLE[scheme], color=c,
                        label=f'{M}-{scheme}')
            sim = results[(scheme, M, False)]
            mask = sim['pb'] > 0
            ax.semilogy(sim['ebn0'][mask], sim['pb'][mask], MARKER[scheme],
                        color=c, markerfacecolor='none', markersize=5)

    ax.set_xlabel(r'$E_b/N_0$ [dB]')
    ax.set_ylabel(r'$P_b$')
    ax.set_title('Probabilidad de error de bit: M-FSK vs M-QAM')
    ax.set_xlim(0, 10)
    ax.set_xticks(range(0, 11))
    ax.set_ylim(1e-7, 1)
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc='lower left',
              title='Línea: teórica — marcador: simulada',
              title_fontsize=8)
    fig.tight_layout()

    out = IMG_DIR / 'Pb_comparacion.png'
    fig.savefig(out, dpi=200)
    print(f'Guardado: {out}')


# --------------------------------------------------------------------------
# Figura 2: plano de eficiencia espectral
# --------------------------------------------------------------------------
def plot_efficiency_plane():
    fig, ax = plt.subplots(figsize=(6.4, 4.8))

    # Límite de Shannon: Eb/N0 >= (2^r - 1)/r, con r = R/B
    r = np.logspace(np.log10(0.05), np.log10(8), 400)
    ebn0_shannon = 10 * np.log10((2**r - 1) / r)
    ax.semilogy(ebn0_shannon, r, 'k-', label='Límite de Shannon')
    ax.axvline(10 * np.log10(np.log(2)), color='gray', linestyle=':',
               label=r'Límite absoluto ($-1{,}59$ dB)')

    print(f'\nEb/N0 requerida para Pb = {PB_TARGET:g} y eficiencia R/B')
    for scheme in ORDERS:
        pts = []
        for M in ORDERS[scheme]:
            x = required_ebn0(scheme, M)
            y = spectral_efficiency(scheme, M)
            pts.append((x, y))
            print(f'  {M:2d}-{scheme}: {x:5.2f} dB   R/B = {y:.3f}')
            ax.annotate(f'M={M}', (x, y), textcoords='offset points',
                        xytext=(6, 4), fontsize=8)
        pts = np.array(pts)
        ax.semilogy(pts[:, 0], pts[:, 1], MARKER[scheme] + LINESTYLE[scheme],
                    label=f'M-{scheme}')

    ax.set_xlabel(r'$E_b/N_0$ requerida [dB]')
    ax.set_ylabel(r'Eficiencia espectral $R/B$ [bit/s/Hz]')
    ax.set_title(rf'Plano de eficiencia espectral ($P_b = 10^{{-5}}$)')
    ax.set_xlim(-3, 16)
    ax.set_ylim(0.1, 8)
    ticks = [0.1, 0.25, 0.5, 1, 2, 4, 8]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f'{t:g}' for t in ticks])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=8, loc='upper left')
    fig.tight_layout()

    out = IMG_DIR / 'plano_eficiencia.png'
    fig.savefig(out, dpi=200)
    print(f'Guardado: {out}')


def main():
    results = load_results()
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    plot_pb_comparison(results)
    plot_efficiency_plane()
    plt.show()


if __name__ == '__main__':
    main()
