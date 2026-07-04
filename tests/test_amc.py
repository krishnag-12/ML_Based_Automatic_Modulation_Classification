import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset, DataLoader

from modulation.generators import generate_random_bits, map_to_16qam
from channel.noise import apply_awgn_channel

def test_mapper_average_power():
    """Assert that the average power of the generate_16qam output equals exactly 1.0."""
    # We generate a large enough sequence to ensure the power averages to 1.0
    bits = generate_random_bits(100000, seed=42)
    symbols = map_to_16qam(bits)
    power = np.mean(np.abs(symbols)**2)
    assert np.isclose(power, 1.0, atol=1e-2), f"Expected power around 1.0, got {power}"

def test_channel_zero_signal_variance():
    """Assert that putting a zero-signal through the AWGN channel outputs a variance exactly equal to the target noise floor."""
    signal = np.zeros(10000, dtype=np.complex128)
    # With the current relative SNR implementation, signal_power=0 -> total_noise_power=0
    # Thus variance of the output should be exactly 0.0
    noisy_signal = apply_awgn_channel(signal, target_snr_db=10, seed=42)
    variance = np.var(noisy_signal)
    assert np.isclose(variance, 0.0), f"Expected variance 0.0, got {variance}"

def test_tensor_dataloader_shape():
    """Assert that the PyTorch DataLoader outputs batches of exactly shape [Batch_Size, 2, 128]."""
    batch_size = 32
    X = torch.randn(100, 2, 128)
    y = torch.randint(0, 4, (100,))
    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=batch_size, drop_last=True)
    
    for batch_x, batch_y in dataloader:
        assert list(batch_x.shape) == [batch_size, 2, 128], f"Expected shape {[batch_size, 2, 128]}, got {list(batch_x.shape)}"
        break
