# ML Based Automatic Modulation Classification
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)

A Deep Learning project for Automatic Modulation Classification (AMC) using simulated communication channels and PyTorch.

## Visuals
Here are the performance plots of the model on different Signal-to-Noise Ratios (SNRs) and the confusion matrix:

### Accuracy vs SNR
![Accuracy vs SNR](results/2_accuracy_vs_snr.png)

### Confusion Matrix
![Confusion Matrix](results/1_confusion_matrix.png)

## Architecture
The data generation and classification pipeline follows this flow:

`Bits -> Mappers -> CFO/Fading/AWGN -> Tensor [2, 128] -> 1D-CNN -> Softmax`

## Installation

To set up the project locally:

1. Create a virtual environment:
   ```bash
   python -m venv venv
   ```
2. Activate the virtual environment:
   - On Windows: `venv\Scripts\activate`
   - On Linux/Mac: `source venv/bin/activate`
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the following scripts in order to reproduce the results:

1. **Generate the Dataset:**
   ```bash
   python generate_dataset.py
   ```
2. **Train the Model:**
   ```bash
   python train_model.py
   ```
3. **Evaluate the Model:**
   ```bash
   python evaluate_model.py
   ```

## Future Work
Future iterations of this project will involve moving to a ResNet architecture and training on GPUs with millions of samples to push the 256-QAM accuracy higher.
