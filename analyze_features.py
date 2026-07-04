"""
Exploratory Data Analysis (EDA) for AMC Features.
Visualizes how well our extracted statistical features separate different modulation classes.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    print("Loading dataset for Feature Analysis...")
    df = pd.read_csv('data/amc_extracted_dataset.csv')
    
    # Ensure results directory exists
    os.makedirs('results', exist_ok=True)
    
    # ---------------------------------------------------------
    # 1. Feature Correlation Heatmap
    # ---------------------------------------------------------
    print("Generating Correlation Heatmap...")
    plt.figure(figsize=(12, 10))
    
    # Drop string columns to calculate numerical correlations
    numeric_df = df.drop(columns=['modulation'])
    correlation_matrix = numeric_df.corr()
    
    sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Feature Correlation Matrix', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/feature_correlation_heatmap.png', dpi=300)
    plt.close()
    
    # ---------------------------------------------------------
    # 2. Cumulant Separation at High SNR (15 dB)
    # ---------------------------------------------------------
    print("Generating Boxplots for C42 at 15 dB SNR...")
    df_high_snr = df[df['snr'] == 15]
    
    plt.figure(figsize=(8, 6))
    sns.boxplot(x='modulation', y='c42_abs', data=df_high_snr, palette='viridis')
    plt.title('Separation of C42 Cumulant by Modulation (SNR = 15 dB)', fontsize=14)
    plt.xlabel('Modulation Scheme')
    plt.ylabel('Absolute Value of C42 |C42|')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('results/boxplot_c42_high_snr.png', dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # 3. Cumulant Collapse at Low SNR (-10 dB)
    # ---------------------------------------------------------
    print("Generating Boxplots for C42 at -10 dB SNR...")
    df_low_snr = df[df['snr'] == -10]
    
    plt.figure(figsize=(8, 6))
    sns.boxplot(x='modulation', y='c42_abs', data=df_low_snr, palette='viridis')
    plt.title('Collapse of C42 Cumulant by Modulation (SNR = -10 dB)', fontsize=14)
    plt.xlabel('Modulation Scheme')
    plt.ylabel('Absolute Value of C42 |C42|')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('results/boxplot_c42_low_snr.png', dpi=300)
    plt.close()

    print("[SUCCESS] Feature analysis complete! Check the 'results/' folder for images.")

if __name__ == '__main__':
    main()