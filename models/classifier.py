import torch
import torch.nn as nn
import torch.nn.functional as F

class AMC_CNN1D(nn.Module):
    def __init__(self, num_classes=8):
        super(AMC_CNN1D, self).__init__()
        # Input shape: [Batch, 2, 128]
        self.conv1 = nn.Conv1d(in_channels=2, out_channels=64, kernel_size=7, padding=3)
        self.pool1 = nn.MaxPool1d(2) # Output shape: [Batch, 64, 64]
        
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=5, padding=2)
        self.pool2 = nn.MaxPool1d(2) # Output shape: [Batch, 128, 32]
        
        self.conv3 = nn.Conv1d(in_channels=128, out_channels=128, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool1d(2) # Output shape: [Batch, 128, 16]
        
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 16, 256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_classes)
        
    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.pool3(F.relu(self.conv3(x)))
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class AMC_LSTM(nn.Module):
    def __init__(self, num_classes=8):
        super(AMC_LSTM, self).__init__()
        # Input shape for LSTM: [Batch, SequenceLength, Features]
        # We need to permute from [Batch, 2, 128] -> [Batch, 128, 2]
        self.lstm = nn.LSTM(input_size=2, hidden_size=128, num_layers=2, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(128, num_classes)
        
    def forward(self, x):
        # x is [Batch, Channels, SeqLen]
        x = x.permute(0, 2, 1) # -> [Batch, SeqLen, Channels]
        out, (h_n, c_n) = self.lstm(x)
        # out shape: [Batch, SeqLen, HiddenSize]
        # Take the output of the last time step
        last_out = out[:, -1, :]
        logits = self.fc(last_out)
        return logits
