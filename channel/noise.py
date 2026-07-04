"""
Channel Simulation Module for Automatic Modulation Classification.
Implements the Additive White Gaussian Noise (AWGN) impairment model.
"""

import numpy as np

def apply_awgn_channel(signal: np.ndarray, target_snr_db: float, seed: int = None) -> np.ndarray:
    """
    Applies complex Additive White Gaussian Noise to an incoming baseband signal array.
    
    Args:
        signal: 1D complex numpy array representing baseband transmission symbols.
        target_snr_db: Targeted signal-to-noise ratio in decibels.
        seed: Random seed for deterministic reproducibility.
        
    Returns:
        A 1D complex numpy array containing the noisy signal.
    """
    if seed is not None:
        np.random.seed(seed)
        
    # Calculate measured linear power of the input signal instantiation
    # Ps = Mean of the squared absolute magnitudes
    signal_power = np.mean(np.abs(signal) ** 2)
    
    # Convert targeted decibel SNR back to its linear scale representation
    linear_snr = 10 ** (target_snr_db / 10.0)
    
    # Calculate required total linear noise power
    total_noise_power = signal_power / linear_snr
    
    # Distribute total noise power equally across the In-Phase and Quadrature axes
    axis_standard_deviation = np.sqrt(total_noise_power / 2.0)
    
    # Generate independent zero-mean Gaussian realizations for each axis
    noise_real = np.random.normal(0.0, axis_standard_deviation, size=len(signal))
    noise_imag = np.random.normal(0.0, axis_standard_deviation, size=len(signal))
    
    # Combine real and imaginary noise into a complex array
    complex_noise = noise_real + 1j * noise_imag
    
    # Return the noisy signal corrupted by the noise channel
    return signal + complex_noise

def apply_cfo(signal: np.ndarray, normalized_cfo: float) -> np.ndarray:
    """
    Applies Carrier Frequency Offset (CFO) to the baseband signal.
    This causes a continuous phase rotation over time.
    
    Args:
        signal: 1D complex numpy array.
        normalized_cfo: CFO normalized to the sampling rate (delta_f / f_s).
        
    Returns:
        Signal with applied CFO.
    """
    t = np.arange(len(signal))
    # Spin the constellation by e^(j * 2 * pi * f * t)
    cfo_phasor = np.exp(1j * 2 * np.pi * normalized_cfo * t)
    return signal * cfo_phasor

def apply_cpo(signal: np.ndarray, phase_offset_rad: float) -> np.ndarray:
    """
    Applies a static Carrier Phase Offset (CPO) to the baseband signal.
    
    Args:
        signal: 1D complex numpy array.
        phase_offset_rad: Phase offset in radians.
        
    Returns:
        Signal with applied CPO.
    """
    # Rotate the whole constellation by a fixed angle
    cpo_phasor = np.exp(1j * phase_offset_rad)
    return signal * cpo_phasor

def apply_multipath_fading(signal: np.ndarray, taps: list, seed: int = None) -> np.ndarray:
    """
    Applies multipath fading (Rayleigh/Rician) using a tapped delay line model.
    
    Args:
        signal: 1D complex numpy array.
        taps: List of complex gains for each tap.
        seed: Random seed for reproducibility.
        
    Returns:
        Faded signal.
    """
    if seed is not None:
        np.random.seed(seed)
        
    # Convolve the signal with the multipath taps
    faded_signal = np.convolve(signal, taps, mode='same')
    return faded_signal