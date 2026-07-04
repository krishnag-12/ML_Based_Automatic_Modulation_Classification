"""
Deep Learning Training Pipeline for AMC.
Loads raw I/Q tensors, splits into train/test, trains a 1D-CNN,
and saves the best model weights.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from models.classifier import AMC_CNN1D

def main():
    print("==================================================")
    print("Starting Deep Learning Training Pipeline...")
    print("==================================================")

    # 1. Load the Dataset
    data_path = 'data/amc_dataset.npz'
    if not os.path.exists(data_path):
        raise FileNotFoundError("Dataset not found. Run generate_dataset.py first.")
    
    print("[INFO] Loading dataset from npz...")
    dataset = np.load(data_path)
    X = dataset['X']
    y_raw = dataset['y']
    snr = dataset['snr']
    
    # Map labels to integers
    classes = sorted(list(set(y_raw)))
    label_to_idx = {lbl: i for i, lbl in enumerate(classes)}
    y = np.array([label_to_idx[lbl] for lbl in y_raw], dtype=np.int64)

    # 3. Train-Test Split (80% Train, 20% Test)
    print("[INFO] Partitioning data into Train and Test splits...")
    X_train, X_test, y_train, y_test, snr_train, snr_test = train_test_split(
        X, y, snr, test_size=0.20, random_state=42, stratify=y
    )

    # Save test data for evaluate_model.py
    os.makedirs('models', exist_ok=True)
    np.savez_compressed('models/test_data.npz', X_test=X_test, y_test=y_test, snr_test=snr_test)
    np.save('models/classes.npy', np.array(classes))

    # Convert to PyTorch tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    
    train_dataset = TensorDataset(X_train_t, y_train_t)
    
    batch_size = 128
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 4. Initialize Model, Loss, and Optimizer
    print(f"[INFO] Initializing 1D-CNN Model for {len(classes)} classes...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")
    
    model = AMC_CNN1D(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 5. Training Loop
    epochs = 10
    print("[INFO] Commencing Training Phase...")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        epoch_loss = running_loss / total
        epoch_acc = 100 * correct / total
        print(f"   -> Epoch {epoch+1:02d}/{epochs} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.2f}%")

    # 6. Save the Model
    print("\\n[INFO] Saving model weights to 'models/' directory...")
    torch.save(model.state_dict(), 'models/amc_cnn1d.pth')
    print("[SUCCESS] Pipeline finished. Ready for Final Evaluation.")
    print("==================================================")

if __name__ == '__main__':
    main()