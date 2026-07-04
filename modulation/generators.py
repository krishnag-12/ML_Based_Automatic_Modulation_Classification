"""
Signal Generation Module for Automatic Modulation Classification.
Handles random bit streams generation and mapping into power-normalized, 
complex baseband symbols for various modulations.
"""

import numpy as np
import scipy.ndimage

def generate_random_bits(num_bits: int, seed: int = None) -> np.ndarray:
    """
    Generates a stream of uniformly distributed independent binary bits.
    """
    if seed is not None:
        np.random.seed(seed)
    return np.random.randint(0, 2, size=num_bits, dtype=np.int8)

def map_to_bpsk(bits: np.ndarray) -> np.ndarray:
    symbols = np.zeros(len(bits), dtype=np.complex128)
    symbols.real = 2 * bits - 1
    symbols.imag = 0.0
    return symbols

def map_to_qpsk(bits: np.ndarray) -> np.ndarray:
    if len(bits) % 2 != 0:
        bits = bits[:-1]
    pairs = bits.reshape(-1, 2)
    symbols = np.zeros(len(pairs), dtype=np.complex128)
    symbols.real = (2 * pairs[:, 0] - 1)
    symbols.imag = (2 * pairs[:, 1] - 1)
    return symbols / np.sqrt(2.0)

def map_to_16qam(bits: np.ndarray) -> np.ndarray:
    remainder = len(bits) % 4
    if remainder != 0:
        bits = bits[:-remainder]
    quads = bits.reshape(-1, 4)
    symbols = np.zeros(len(quads), dtype=np.complex128)
    gray_map = {(0, 0): -3.0, (0, 1): -1.0, (1, 1):  1.0, (1, 0):  3.0}
    b0, b1, b2, b3 = quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]
    for bit_pair, coordinate in gray_map.items():
        mask_i = (b0 == bit_pair[0]) & (b1 == bit_pair[1])
        symbols.real[mask_i] = coordinate
        mask_q = (b2 == bit_pair[0]) & (b3 == bit_pair[1])
        symbols.imag[mask_q] = coordinate
    return symbols / np.sqrt(10.0)

def generate_qam(bits: np.ndarray, m: int) -> np.ndarray:
    k = int(np.log2(m))
    if len(bits) % k != 0:
        bits = bits[:-(len(bits) % k)]
    k_per_axis = k // 2
    levels = 2**k_per_axis
    symbols_bits = bits.reshape(-1, k)
    i_bits = symbols_bits[:, :k_per_axis]
    q_bits = symbols_bits[:, k_per_axis:]
    i_ints = i_bits.dot(1 << np.arange(k_per_axis - 1, -1, -1))
    q_ints = q_bits.dot(1 << np.arange(k_per_axis - 1, -1, -1))
    i_pam = 2 * i_ints - (levels - 1)
    q_pam = 2 * q_ints - (levels - 1)
    symbols = i_pam + 1j * q_pam
    norm_factor = np.sqrt(2.0 / 3.0 * (m - 1))
    return symbols / norm_factor

def map_to_fsk(bits: np.ndarray, sps: int = 4) -> np.ndarray:
    freqs = np.where(bits == 1, 0.25, -0.25)
    freqs_repeated = np.repeat(freqs, sps)
    phase = np.cumsum(freqs_repeated * 2 * np.pi / sps)
    return np.exp(1j * phase)

def map_to_gfsk(bits: np.ndarray, sps: int = 4) -> np.ndarray:
    freqs = np.where(bits == 1, 0.25, -0.25)
    freqs_repeated = np.repeat(freqs, sps)
    freqs_filtered = scipy.ndimage.gaussian_filter1d(freqs_repeated, sigma=sps/2.0)
    phase = np.cumsum(freqs_filtered * 2 * np.pi / sps)
    return np.exp(1j * phase)

def map_to_ofdm(bits: np.ndarray, num_subcarriers: int = 64, cp_len: int = 16) -> np.ndarray:
    qpsk_symbols = map_to_qpsk(bits)
    num_blocks = len(qpsk_symbols) // num_subcarriers
    if num_blocks == 0:
        return np.array([], dtype=np.complex128)
    qpsk_symbols = qpsk_symbols[:num_blocks * num_subcarriers]
    blocks = qpsk_symbols.reshape(num_blocks, num_subcarriers)
    time_blocks = np.fft.ifft(blocks, axis=1) * np.sqrt(num_subcarriers)
    cp = time_blocks[:, -cp_len:]
    ofdm_blocks = np.concatenate([cp, time_blocks], axis=1)
    return ofdm_blocks.flatten()

def generate_signal_burst(mod_type: str, num_symbols: int, seed: int = None) -> np.ndarray:
    """
    Orchestrator to generate a power-normalized baseband burst for a specific modulation.
    """
    mod_type_upper = mod_type.upper()
    
    if mod_type_upper == 'BPSK':
        bits = generate_random_bits(num_symbols, seed)
        return map_to_bpsk(bits)
    elif mod_type_upper == 'QPSK':
        bits = generate_random_bits(num_symbols * 2, seed)
        return map_to_qpsk(bits)
    elif mod_type_upper in ['16QAM', '16-QAM']:
        bits = generate_random_bits(num_symbols * 4, seed)
        return map_to_16qam(bits)
    elif mod_type_upper in ['64QAM', '64-QAM']:
        bits = generate_random_bits(num_symbols * 6, seed)
        return generate_qam(bits, 64)[:num_symbols]
    elif mod_type_upper in ['256QAM', '256-QAM']:
        bits = generate_random_bits(num_symbols * 8, seed)
        return generate_qam(bits, 256)[:num_symbols]
    elif mod_type_upper == 'FSK':
        sps = 4
        bits = generate_random_bits(int(np.ceil(num_symbols / sps)), seed)
        sig = map_to_fsk(bits, sps)
        return sig[:num_symbols]
    elif mod_type_upper == 'GFSK':
        sps = 4
        bits = generate_random_bits(int(np.ceil(num_symbols / sps)), seed)
        sig = map_to_gfsk(bits, sps)
        return sig[:num_symbols]
    elif mod_type_upper == 'OFDM':
        num_blocks = int(np.ceil(num_symbols / 80.0))
        bits = generate_random_bits(num_blocks * 128, seed)
        ofdm_signal = map_to_ofdm(bits, num_subcarriers=64, cp_len=16)
        return ofdm_signal[:num_symbols]
    else:
        raise ValueError(f"Unsupported modulation type: {mod_type}")