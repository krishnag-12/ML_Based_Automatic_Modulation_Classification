import numpy as np
from modulation.generators import generate_signal_burst

# Generate 5 symbols for each modulation
bpsk_sig = generate_signal_burst('BPSK', 5)
qpsk_sig = generate_signal_burst('QPSK', 5)
qam16_sig = generate_signal_burst('16QAM', 5)

print("--- 5 BPSK Symbols ---")
print(np.round(bpsk_sig, 2))

print("\n--- 5 QPSK Symbols ---")
print(np.round(qpsk_sig, 2))

print("\n--- Average Power Check ---")
# To calculate Average Power, we take the mean of the squared absolute values.
# If our normalization factors are correct, these should all equal exactly 1.0!
print(f"BPSK Power:  {np.mean(np.abs(generate_signal_burst('BPSK', 10000))**2):.4f}")
print(f"QPSK Power:  {np.mean(np.abs(generate_signal_burst('QPSK', 10000))**2):.4f}")
print(f"16QAM Power: {np.mean(np.abs(generate_signal_burst('16QAM', 10000))**2):.4f}")