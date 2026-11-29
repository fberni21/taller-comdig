"""Informe F.f — Muestra de texto transmitida a Eb/N0 = 6 dB.

Transmite unas líneas del texto por la cadena completa del sistema,
para la modulación y M seleccionados en el ítem d, sin codificación y con
el código (15, 11), y muestra el texto original y los dos textos recibidos.

El código de Huffman se construye con las probabilidades del texto
completo (igual que en src/main.py); solo se transmiten las líneas de la
muestra. Se usa la misma semilla de ruido (42) que src/main.py.

Uso (desde la raíz del repo):
    python src/plots/ff_muestra_texto.py
"""
import sys
from pathlib import Path

import numpy as np

# Permite importar los módulos del sistema que están en src/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import source                                    # noqa: E402
from channel import Channel                      # noqa: E402
from channel_decoder import ChannelDecoder       # noqa: E402
from channel_encoder import ChannelEncoder       # noqa: E402
from demodulator import Demodulator              # noqa: E402
from main import G                               # noqa: E402
from modulator import FskModulator, QamModulator # noqa: E402
from utils import compute_char_probs             # noqa: E402

from common import REPO_ROOT                     # noqa: E402
from fd_pe_codificacion import M, SCHEME         # noqa: E402

TEXT_PATH = REPO_ROOT / 'textos' / 'shakespeare.txt'
EBN0_DB = 6.0
SEED = 42
# Líneas de la muestra (numeración desde 1): monólogo de Hamlet
FIRST_LINE, LAST_LINE = 25605, 25609


def transmit(sample, code_map, channel_encode):
    """Pasa `sample` por la cadena TX -> canal AWGN -> RX completa."""
    encoder = source.SourceEncoder(code_map)
    decoder = source.SourceDecoder(code_map)
    bits = encoder.encode([ord(c) for c in sample])

    if channel_encode:
        ch_enc = ChannelEncoder(G)
        tx_bits, ch_pad = ch_enc.encode(bits)
        rate = ch_enc.input_bits / ch_enc.output_bits
    else:
        tx_bits, ch_pad, rate = bits, 0, 1.0

    Mod = QamModulator if SCHEME == 'QAM' else FskModulator
    modulator = Mod(order=M, code_rate=rate)
    symbols, mod_pad = modulator.modulate(tx_bits)

    N0 = 1.0 / 10**(EBN0_DB / 10)                # Eb = 1
    received = Channel(N0=N0, seed=SEED).transmit(symbols)

    rx_bits, _ = Demodulator(modulator.mapping).demodulate(received, mod_pad)

    if channel_encode:
        ch_dec = ChannelDecoder(G)
        rx_bits = ch_dec.decode(ch_dec.parity_check, ch_dec.syndrome_table,
                                rx_bits, ch_pad)

    n_err = sum(a != b for a, b in zip(bits, rx_bits))
    text, _ = decoder.decode(rx_bits)
    return text, n_err, len(bits)


def main():
    with open(TEXT_PATH, 'r') as f:
        text = f.read()

    probs = compute_char_probs(np.array([ord(c) for c in text]))
    code_map = source.HuffmanEncoder(probs).code_map

    lines = text.splitlines(keepends=True)
    sample = ''.join(lines[FIRST_LINE - 1:LAST_LINE])

    print(f'{M}-{SCHEME}, Eb/N0 = {EBN0_DB} dB\n')
    print('=== Texto transmitido ===')
    print(sample)
    for coded, name in [(False, 'sin codificación'),
                        (True, 'con código (15, 11)')]:
        rx, n_err, n_bits = transmit(sample, code_map, coded)
        print(f'=== Texto recibido, {name} '
              f'({n_err} bits erróneos de {n_bits}) ===')
        print(rx)


if __name__ == '__main__':
    main()
