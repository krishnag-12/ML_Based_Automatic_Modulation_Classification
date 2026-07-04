"""
Utility script to execute the complete AMC Dataset Generation Architecture.
Generates signals, applies noise channel and advanced impairments, and
serializes the raw I/Q tensors to disk.
"""

import os
import numpy as np

from modulation.generators import generate_signal_burst
from channel.noise import apply_awgn_channel, apply_cfo, apply_cpo, apply_multipath_fading

def main():
    print("==================================================")
    print("Starting AMC Dataset Generation Architecture (DL Version)...")
    print("==================================================")
    
    # Configuration parameters
    samples_per_config = 1000
    frame_size = 128
    seed = 42
    
    # Set global numpy seed for reproducibility
    np.random.seed(seed)
    
    supported_modulations = ['BPSK', 'QPSK', '16QAM', '64QAM', '256QAM', 'FSK', 'GFSK', 'OFDM']
    snr_range_db = [-20, -15, -10, -5, 0, 5, 10, 15, 20]
    
    X_list = []
    y_list = []
    snr_list = []
    
    total_expected = len(supported_modulations) * len(snr_range_db) * samples_per_config
    counter = 0
    
    for mod_label in supported_modulations:
        print(f"[INFO] Generating data for modulation: {mod_label}")
        for snr_level in snr_range_db:
            for _ in range(samples_per_config):
                # 1. Generate clean complex baseband symbols
                clean_signal = generate_signal_burst(mod_label, frame_size, seed=None)
                
                # 2. Apply advanced channel impairments
                # Random CFO: max offset +/- 0.05
                cfo_val = np.random.uniform(-0.05, 0.05)
                signal_cfo = apply_cfo(clean_signal, cfo_val)
                
                # Random CPO: max offset +/- pi
                cpo_val = np.random.uniform(-np.pi, np.pi)
                signal_cpo = apply_cpo(signal_cfo, cpo_val)
                
                # Random Multipath Fading
                # 3 taps with exponential decay profile
                taps = np.array([1.0, 0.5 * np.exp(1j * np.random.uniform(0, 2*np.pi)), 0.2 * np.exp(1j * np.random.uniform(0, 2*np.pi))])
                taps = taps / np.linalg.norm(taps) # Normalize power
                signal_faded = apply_multipath_fading(signal_cpo, taps, seed=None)
                # Keep original size
                signal_faded = signal_faded[:frame_size]
                
                # 3. Apply AWGN channel noise impairment
                noisy_signal = apply_awgn_channel(signal_faded, target_snr_db=snr_level, seed=None)
                
                # 4. Convert to 2D Tensor [2, 128]
                tensor_iq = np.stack([np.real(noisy_signal), np.imag(noisy_signal)], axis=0)
                
                # Append to lists
                X_list.append(tensor_iq)
                y_list.append(mod_label)
                snr_list.append(snr_level)
                
                counter += 1
                
            print(f"   -> Finished SNR level: {snr_level} dB")

    # Convert to numpy arrays
    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list)
    snr = np.array(snr_list, dtype=np.float32)
    
    # Ensure the destination data/ directory exists
    os.makedirs('data', exist_ok=True)
    
    # Export data to compressed numpy file
    output_path = 'data/amc_dataset.npz'
    np.savez_compressed(output_path, X=X, y=y, snr=snr)
    
    print("==================================================")
    print(f"[SUCCESS] Generation pipeline finished successfully!")
    print(f"Total Samples Saved: {X.shape[0]}")
    print(f"Data Shape: {X.shape}")
    print(f"File Saved To: {output_path}")
    print("==================================================")

if __name__ == '__main__':
    main()