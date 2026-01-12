# PyTorch Neural Network Starter Code
# File: pytorch_neural_network.py
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

class SimpleNN(nn.Module):
    """Simple feedforward neural network in PyTorch"""
    
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleNN, self).__init__()
        
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return x

def train_model(model, train_loader, criterion, optimizer, epochs=100):
    losses = []
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(train_loader)
        losses.append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {avg_loss:.4f}")
    
    return losses

def pytorch_moons_example():
    """Two moons classification in PyTorch."""
    print("=" * 60)
    print("PYTORCH NEURAL NETWORK - TWO MOONS")
    print("=" * 60)

    # Generate data
    X, y = make_moons(n_samples=500, noise=0.2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Convert to tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
    X_test_t  = torch.tensor(X_test, dtype=torch.float32)
    y_test_t  = torch.tensor(y_test.reshape(-1, 1), dtype=torch.float32)

    train_ds = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    # Model, loss, optimizer
    model = SimpleNN(input_size=2, hidden_size=16, output_size=1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    losses = []

    for epoch in range(200):
        epoch_loss = 0.0
        model.train()
        for Xb, yb in train_loader:
            Xb = Xb.to(device)
            yb = yb.to(device)

            outputs = model(Xb)
            loss = criterion(outputs, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        losses.append(avg_loss)
        if (epoch + 1) % 20 == 0:
            print(f"Epoch [{epoch+1}/200], Loss: {avg_loss:.4f}")

    # Evaluate
    model.eval()
    with torch.no_grad():
        preds = model(X_test_t.to(device))
        preds_bin = (preds > 0.5).float().cpu().numpy()
        acc = (preds_bin == y_test.reshape(-1, 1)).mean()
        print(f"Test Accuracy: {acc:.4f}")

    # Plot loss
    plt.figure(figsize=(10, 4))
    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("PyTorch Training Loss - Two Moons")
    plt.grid(True)
    plt.savefig("../plots/pytorch_two_moons_loss.png", dpi=150)
    plt.show()

def pytorch_xor_example():
    """XOR problem in PyTorch."""
    print("=" * 60)
    print("PYTORCH NEURAL NETWORK - XOR PROBLEM")
    print("=" * 60)
    
    # XOR dataset
    X = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.float32)
    y = torch.tensor([[0.0], [1.0], [1.0], [0.0]], dtype=torch.float32)
    
    train_ds = TensorDataset(X, y)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=False)
    
    # Model
    model = SimpleNN(input_size=2, hidden_size=4, output_size=1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.1)
    
    losses = []
    
    # Train
    for epoch in range(1000):
        epoch_loss = 0.0
        model.train()
        for Xb, yb in train_loader:
            Xb = Xb.to(device)
            yb = yb.to(device)
            
            outputs = model(Xb)
            loss = criterion(outputs, yb)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(train_loader)
        losses.append(avg_loss)
        if (epoch + 1) % 200 == 0:
            print(f"Epoch [{epoch+1}/1000], Loss: {avg_loss:.4f}")
    
    # Evaluate
    model.eval()
    with torch.no_grad():
        preds = model(X.to(device))
        preds_bin = (preds > 0.5).float().cpu().numpy()
        print("\nPredictions:")
        for i in range(len(X)):
            print(f"Input: {X[i].tolist()} -> Predicted: {preds_bin[i][0]:.0f}, Actual: {y[i].item():.0f}")
        acc = (preds_bin == y.numpy()).mean()
        print(f"Accuracy: {acc:.4f}")
    
    # Plot loss
    plt.figure(figsize=(10, 4))
    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("PyTorch Training Loss - XOR")
    plt.grid(True)
    plt.savefig("../plots/pytorch_xor_loss.png", dpi=150)
    plt.show()

def check_gpu():
    print("=" * 60)
    print("CHECKING GPU AVAILABILITY")
    print("=" * 60)
    
    if torch.cuda.is_available():
        print("✓ CUDA is available!")
        print(f"  Device: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA Version: {torch.version.cuda}")
        print(f"  Number of GPUs: {torch.cuda.device_count()}")
    else:
        print("⚠ CUDA not available - using CPU")
    
    print(f"\nPyTorch Version: {torch.__version__}")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    check_gpu()
    pytorch_xor_example()
    pytorch_moons_example()
