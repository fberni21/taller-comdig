"""Informe F.a — Probabilidad de error de símbolo vs Eb/N0, sin codificación.

Para cada modulación asignada (M-FSK y M-QAM) grafica Pe teórica (línea)
y simulada (marcadores) para los valores de M simulados.

Uso (desde la raíz del repo):
    python src/plots/fa_pe_simbolo.py

Genera informe/img/Pe_FSK.png e informe/img/Pe_QAM.png
"""
import matplotlib.pyplot as plt
import numpy as np

from common import IMG_DIR, ORDERS, PE_THEORY, load_results

TITLES = {'FSK': 'M-FSK coherente', 'QAM': 'M-QAM (Gray)'}


def plot_pe(results, scheme):
    ebn0_fine = np.linspace(0, 10, 201)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))

    for i, M in enumerate(ORDERS[scheme]):
        color = f'C{i}'
        sim = results[(scheme, M, False)]

        # Teórica: curva continua
        ax.semilogy(ebn0_fine, PE_THEORY[scheme](M, ebn0_fine),
                    color=color, label=f'M = {M} (teórica)')

        # Simulada: se omiten los puntos con Pe = 0 (no representables
        # en escala logarítmica: no hubo errores en la simulación)
        mask = sim['pe'] > 0
        ax.semilogy(sim['ebn0'][mask], sim['pe'][mask], 'o',
                    color=color, markerfacecolor='none',
                    label=f'M = {M} (simulada)')

    ax.set_xlabel(r'$E_b/N_0$ [dB]')
    ax.set_ylabel(r'$P_e$')
    ax.set_title(f'Probabilidad de error de símbolo — {TITLES[scheme]}')
    ax.set_xlim(0, 10)
    ax.set_xticks(range(0, 11))
    ax.set_ylim(1e-7, 1)
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc='lower left')
    fig.tight_layout()

    out = IMG_DIR / f'Pe_{scheme}.png'
    fig.savefig(out, dpi=200)
    print(f'Guardado: {out}')
    return fig


def print_table(results, scheme):
    """Tabla de control teórica vs simulada en consola."""
    print(f'\n{scheme}: Pe teórica / simulada')
    for M in ORDERS[scheme]:
        sim = results[(scheme, M, False)]
        teo = PE_THEORY[scheme](M, sim['ebn0'])
        print(f'  M = {M}')
        for x, t, s in zip(sim['ebn0'], teo, sim['pe']):
            print(f'    {x:4.0f} dB   {t:.3e}   {s:.3e}')


def main():
    results = load_results()
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    for scheme in ORDERS:
        print_table(results, scheme)
        plot_pe(results, scheme)
    plt.show()


if __name__ == '__main__':
    main()
