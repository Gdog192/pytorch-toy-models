# PyTorch Toy Models

Simple PyTorch implementations of neural networks for learning the fundamentals, including XOR problem and two-moons classification.

## Overview

This repository contains basic PyTorch implementations that bridge the gap between understanding neural networks from scratch (NumPy) and using a modern deep learning framework. It demonstrates how core concepts map to PyTorch's API.

## Models & Datasets

### 1. XOR Problem
A classic non-linearly separable problem that requires a multi-layer network. The network learns to solve the XOR logic function.

- **Input**: 2 binary inputs (0,0), (0,1), (1,0), (1,1)
- **Output**: XOR result (0, 1, 1, 0)
- **Architecture**: 2 → 4 → 1 (one hidden layer)
- **Expected Accuracy**: 100%

### 2. Two Moons Classification
Binary classification on the synthetic two-moons dataset, demonstrating the network's ability to learn non-linear decision boundaries.

- **Dataset**: 500 samples with noise=0.2
- **Split**: 80% train, 20% test
- **Architecture**: 2 → 16 → 1
- **Expected Accuracy**: ~95-98%

## Key Concepts

This project demonstrates how concepts from scratch implementations map to PyTorch:

| From Scratch | PyTorch Equivalent |
|--------------|-------------------|
| Manual weight matrices | `nn.Linear` layers |
| Manual activation functions | `nn.ReLU`, `nn.Sigmoid` |
| Manual forward pass | `model.forward()` or `model(x)` |
| Manual backward pass | `loss.backward()` |
| Manual gradient update | `optimizer.step()` |
| Manual loss computation | `nn.BCELoss()` |
| NumPy arrays | `torch.Tensor` |

## Requirements

- Python 3.8+
- PyTorch
- Matplotlib
- scikit-learn

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run All Examples

```bash
python src/pytorch_neural_network.py
```

This will run:
1. GPU availability check
2. XOR problem training and evaluation
3. Two-moons classification training and evaluation

### Run Individual Examples

You can modify the `if __name__ == "__main__"` block to run specific examples.

### Check GPU Availability

```bash
python src/check_gpu.py
```

## Expected Output

### XOR Problem
- Training loss decreases to near zero
- Final accuracy: 100% (4/4 correct)
- Loss curve saved to `plots/pytorch_xor_loss.png`

### Two Moons
- Training loss decreases over 200 epochs
- Test accuracy: ~95-98%
- Loss curve saved to `plots/pytorch_two_moons_loss.png`

## Project Structure

```
pytorch-toy-models/
├── src/
│   ├── pytorch_neural_network.py  # Main implementations
│   └── check_gpu.py                # GPU utility
├── plots/
│   ├── pytorch_xor_loss.png
│   └── pytorch_two_moons_loss.png
├── README.md
└── requirements.txt
```

## What You'll Learn

- How to define neural network models using `nn.Module`
- PyTorch's automatic differentiation system
- Using optimizers (Adam) to update weights
- Working with PyTorch DataLoaders and TensorDatasets
- GPU/CPU device management
- Binary classification with PyTorch

## Model Architecture

Both models use the same `SimpleNN` architecture:

```python
class SimpleNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        self.fc1 = nn.Linear(input_size, hidden_size)  # Hidden layer
        self.relu = nn.ReLU()                          # Activation
        self.fc2 = nn.Linear(hidden_size, output_size) # Output layer
        self.sigmoid = nn.Sigmoid()                    # Output activation
```

- **Hidden Layer**: ReLU activation for non-linearity
- **Output Layer**: Sigmoid activation for binary classification
- **Loss**: Binary Cross-Entropy Loss (BCELoss)
- **Optimizer**: Adam with learning rate 0.01-0.1
