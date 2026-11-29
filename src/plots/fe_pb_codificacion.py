"""Informe F.e — Pb vs Eb/N0 con y sin codificación de canal (15, 11).

Para la modulación y M seleccionados en el ítem d grafica la probabilidad
de error de bit teórica (línea) y simulada (marcadores), sin codificación
y con el código lineal de bloques (15, 11), medida sobre los bits de
información a la salida del decodificador de canal. Además imprime en
consola la tabla de valores graficados en formato LaTeX.

Teórica con código:
  1) Pb de los bits de canal: misma expresión que sin código, evaluada
     en Ec/N0 = (k/n)·Eb/N0.
  2) Pb tras el decodificador: common.pb_decoded(), que considera el
     decodificador por síndrome realmente implementado.

Uso (desde la raíz del repo):
    python src/plots/fe_pb_codificacion.py

Genera informe/img/Pb_codificacion_<MOD>_<M>.png
"""
import matplotlib.pyplot as plt
import numpy as np

from common import (CODE_K, CODE_N, IMG_DIR, PB_THEORY, coded_ebn0_db,
                    load_results, pb_decoded)
from fd_pe_codificacion import M, SCHEME


def theory(ebn0_db):
    """Devuelve (Pb sin código, Pb de canal con código, Pb decodificada)."""
    pb = PB_THEORY[SCHEME]
    uncoded = pb(M, ebn0_db)
    channel = pb(M, coded_ebn0_db(ebn0_db))
    return uncoded, channel, pb_decoded(channel)


def plot_pb_coding(results):
    ebn0_fine = np.linspace(0, 10, 201)
    uncoded, channel, decoded = theory(ebn0_fine)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))

    cases = [(False, 'C0', 'o', 'sin codificación', uncoded),
             (True, 'C3', 's', f'con código ({CODE_N}, {CODE_K})', decoded)]

    for coded, color, marker, name, curve in cases:
        sim = results[(SCHEME, M, coded)]
        ax.semilogy(ebn0_fine, curve, color=color, label=f'Teórica, {name}')
        mask = sim['pb'] > 0
        ax.semilogy(sim['ebn0'][mask], sim['pb'][mask], marker,
                    color=color, markerfacecolor='none',
                    label=f'Simulada, {name}')

    ax.set_xlabel(r'$E_b/N_0$ [dB]')
    ax.set_ylabel(r'$P_b$')
    ax.set_title(f'Probabilidad de error de bit — {M}-{SCHEME}')
    ax.set_xlim(0, 10)
    ax.set_xticks(range(0, 11))
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=8, loc='lower left')
    fig.tight_layout()

    out = IMG_DIR / f'Pb_codificacion_{SCHEME}_{M}.png'
    fig.savefig(out, dpi=200)
    print(f'Guardado: {out}')


def print_latex_table(results):
    """Imprime el cuerpo de la tabla de valores graficados (LaTeX)."""
    unc = results[(SCHEME, M, False)]
    cod = results[(SCHEME, M, True)]
    x = unc['ebn0']
    teo_unc, teo_ch, teo_dec = theory(x)

    print('\n% Eb/N0 & teo s/cod & sim s/cod & teo c/cod & sim c/cod')
    for row in zip(x, teo_unc, unc['pb'], teo_dec, cod['pb']):
        vals = ' & '.join(f'\\num{{{v:.3e}}}' for v in row[1:])
        print(f'        {row[0]:.0f} & {vals} \\\\')

    print('\n% Control: Pb de canal (antes de decodificar) con código')
    for xi, p in zip(x, teo_ch):
        print(f'%   {xi:4.0f} dB  {p:.3e}')


def main():
    results = load_results()
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    plot_pb_coding(results)
    print_latex_table(results)
    plt.show()


if __name__ == '__main__':
    main()
