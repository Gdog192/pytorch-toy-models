import torch

def check_gpu():
    """Check GPU availability and print device information."""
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
