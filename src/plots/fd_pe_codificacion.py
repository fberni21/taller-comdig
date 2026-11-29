"""Informe F.d — Pe vs Eb/N0 con y sin codificación de canal (15, 11).

Para una modulación y M seleccionados grafica la probabilidad de error de
símbolo teórica (línea) y simulada (marcadores), sin codificación y con
el código lineal de bloques (15, 11). Además imprime en consola la tabla
de valores graficados en formato LaTeX.

Con codificación, la energía por bit de canal es Ec = Eb·k/n, por lo que
la Pe teórica de los símbolos modulados es la misma expresión evaluada en
Ec/N0 = (k/n)·Eb/N0 (desplazamiento de 10·log10(15/11) ≈ 1,35 dB).

Uso (desde la raíz del repo):
    python src/plots/fd_pe_codificacion.py

Genera informe/img/Pe_codificacion_<MOD>_<M>.png
"""
import matplotlib.pyplot as plt
import numpy as np

from common import (CODE_K, CODE_N, IMG_DIR, PE_THEORY, coded_ebn0_db,
                    load_results)

# Modulación seleccionada para los ítems d, e y f
SCHEME, M = 'QAM', 16


def plot_pe_coding(results):
    ebn0_fine = np.linspace(0, 10, 201)
    pe = PE_THEORY[SCHEME]
    fig, ax = plt.subplots(figsize=(6.4, 4.8))

    cases = [(False, 'C0', 'o', 'sin codificación',
              pe(M, ebn0_fine)),
             (True, 'C3', 's', f'con código ({CODE_N}, {CODE_K})',
              pe(M, coded_ebn0_db(ebn0_fine)))]

    for coded, color, marker, name, theory in cases:
        sim = results[(SCHEME, M, coded)]
        ax.semilogy(ebn0_fine, theory, color=color,
                    label=f'Teórica, {name}')
        mask = sim['pe'] > 0
        ax.semilogy(sim['ebn0'][mask], sim['pe'][mask], marker,
                    color=color, markerfacecolor='none',
                    label=f'Simulada, {name}')

    ax.set_xlabel(r'$E_b/N_0$ [dB]')
    ax.set_ylabel(r'$P_e$')
    ax.set_title(f'Probabilidad de error de símbolo — {M}-{SCHEME}')
    ax.set_xlim(0, 10)
    ax.set_xticks(range(0, 11))
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=8, loc='lower left')
    fig.tight_layout()

    out = IMG_DIR / f'Pe_codificacion_{SCHEME}_{M}.png'
    fig.savefig(out, dpi=200)
    print(f'Guardado: {out}')


def print_latex_table(results):
    """Imprime el cuerpo de la tabla de valores graficados (LaTeX)."""
    unc = results[(SCHEME, M, False)]
    cod = results[(SCHEME, M, True)]
    x = unc['ebn0']
    pe = PE_THEORY[SCHEME]
    teo_unc = pe(M, x)
    teo_cod = pe(M, coded_ebn0_db(x))

    print('\n% Eb/N0 & teo s/cod & sim s/cod & teo c/cod & sim c/cod')
    for row in zip(x, teo_unc, unc['pe'], teo_cod, cod['pe']):
        vals = ' & '.join(f'\\num{{{v:.3e}}}' for v in row[1:])
        print(f'        {row[0]:.0f} & {vals} \\\\')


def main():
    results = load_results()
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    plot_pe_coding(results)
    print_latex_table(results)
    plt.show()


if __name__ == '__main__':
    main()
