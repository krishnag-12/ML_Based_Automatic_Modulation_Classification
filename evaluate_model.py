"""
Evaluation Pipeline for AMC Deep Learning Model.
Loads the trained PyTorch model and the saved test data.
Generates the Confusion Matrix and Accuracy vs. SNR curve.
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score
from models.classifier import AMC_CNN1D

def main():
    print("==================================================")
    print("Starting Model Evaluation Pipeline...")
    print("==================================================")

    # 1. Load the Saved Model and Test Data
    print("[INFO] Loading trained model and test datasets...")
    try:
        test_data = np.load('models/test_data.npz')
        X_test = test_data['X_test']
        y_test = test_data['y_test']
        snr_test = test_data['snr_test']
        classes = np.load('models/classes.npy')
    except FileNotFoundError:
        print("[ERROR] Could not find test data. Run train_model.py first.")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AMC_CNN1D(num_classes=len(classes)).to(device)
    
    try:
        model.load_state_dict(torch.load('models/amc_cnn1d.pth', map_location=device))
        model.eval()
    except FileNotFoundError:
        print("[ERROR] Could not find model weights. Run train_model.py first.")
        return

    # Ensure results directory exists
    os.makedirs('results', exist_ok=True)
    
    # Generate overall predictions
    print("[INFO] Running inference on test dataset...")
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    with torch.no_grad():
        outputs = model(X_test_t)
        _, y_pred = torch.max(outputs.data, 1)
        y_pred = y_pred.cpu().numpy()

    # Convert indices back to string labels for the plots
    y_test_labels = [classes[i] for i in y_test]
    y_pred_labels = [classes[i] for i in y_pred]
    class_names = list(classes)

    # ---------------------------------------------------------
    # Plot 1: Overall Confusion Matrix
    # ---------------------------------------------------------
    print("[INFO] Generating Confusion Matrix...")
    cm = confusion_matrix(y_test_labels, y_pred_labels, labels=class_names)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Overall Confusion Matrix (All SNR Levels)')
    plt.ylabel('True Modulation')
    plt.xlabel('Predicted Modulation')
    plt.tight_layout()
    plt.savefig('results/1_confusion_matrix.png', dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # Plot 2: Accuracy vs. SNR Curve
    # ---------------------------------------------------------
    print("[INFO] Calculating Accuracy across individual SNR levels...")
    snr_levels = sorted(np.unique(snr_test))
    accuracies = []

    for snr in snr_levels:
        mask = (snr_test == snr)
        y_test_snr = y_test[mask]
        y_pred_snr = y_pred[mask]
        
        acc = accuracy_score(y_test_snr, y_pred_snr)
        accuracies.append(acc * 100)
        print(f"   -> SNR {int(snr):3d} dB : Accuracy = {acc*100:.2f}%")

    plt.figure(figsize=(9, 6))
    plt.plot(snr_levels, accuracies, marker='o', linewidth=2, color='#2c3e50')
    plt.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
    plt.title('Classification Accuracy vs. Signal-to-Noise Ratio (SNR)', fontsize=14)
    plt.xlabel('Channel SNR (dB)', fontsize=12)
    plt.ylabel('Classification Accuracy (%)', fontsize=12)
    plt.ylim([0, 105])
    plt.xticks(snr_levels)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('results/2_accuracy_vs_snr.png', dpi=300)
    plt.close()

    print("==================================================")
    print("[SUCCESS] Evaluation complete! Check the 'results/' folder for your plots.")
    print("==================================================")

if __name__ == '__main__':
    main()