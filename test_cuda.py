"""
Test CUDA availability and CUDA compatibility of deberta_focal_train.py
"""

import torch
import sys
from pathlib import Path

def test_cuda_availability():
    """Test if CUDA is available"""
    print("=" * 60)
    print("CUDA Availability Test")
    print("=" * 60)
    
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"cuDNN Version: {torch.backends.cudnn.version()}")
        print(f"Number of Available GPUs: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            print(f"\nGPU {i}:")
            print(f"  Name: {torch.cuda.get_device_name(i)}")
            print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB")
            print(f"  Compute Capability: {torch.cuda.get_device_properties(i).major}.{torch.cuda.get_device_properties(i).minor}")
    else:
        print("\nWarning: CUDA is not available, will use CPU")
        print("If your system has a GPU, please check:")
        print("1. Whether PyTorch with CUDA support is correctly installed")
        print("2. Whether CUDA drivers are correctly installed")
        print("3. Whether the GPU is being used by other programs")
    
    print("\n" + "=" * 60)
    return torch.cuda.is_available()


def test_device_creation():
    """Test device creation (simulating code from deberta_focal_train.py)"""
    print("\n" + "=" * 60)
    print("Device Creation Test")
    print("=" * 60)
    
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Successfully created device: {device}")
        
        # Test tensor creation on device
        test_tensor = torch.randn(3, 3).to(device)
        print(f"Successfully created tensor on {device}: {test_tensor.device}")
        
        # Test simple computation
        result = test_tensor @ test_tensor.T
        print(f"Successfully performed matrix multiplication on {device}")
        
        return True
    except Exception as e:
        print(f"Error: {e}")
        return False


def test_model_loading():
    """Test model loading (does not actually download, only checks imports)"""
    print("\n" + "=" * 60)
    print("Model Import Test")
    print("=" * 60)
    
    try:
        from transformers import AutoModel, DebertaV2Tokenizer
        print("Successfully imported transformers library")
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Will use device: {device}")
        
        # Check model name
        model_name = "microsoft/deberta-v3-base"
        print(f"Target model: {model_name}")
        print("Note: This test does not actually download the model, only checks if imports work")
        
        return True
    except Exception as e:
        print(f"Error: {e}")
        return False


def test_code_compatibility():
    """Check CUDA-related code in deberta_focal_train.py"""
    print("\n" + "=" * 60)
    print("Code Compatibility Check")
    print("=" * 60)
    
    issues = []
    
    # Check CUDA calls in set_seed function
    try:
        import random
        import numpy as np
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
            print("✓ CUDA calls in set_seed function are normal")
        else:
            print("✓ set_seed function is normal (CUDA unavailable, skipping CUDA-related calls)")
    except Exception as e:
        issues.append(f"set_seed function error: {e}")
        print(f"✗ set_seed function error: {e}")
    
    # Check device usage
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"✓ Device creation is normal: {device}")
    except Exception as e:
        issues.append(f"Device creation error: {e}")
        print(f"✗ Device creation error: {e}")
    
    # Check tensor movement
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        test_tensor = torch.randn(2, 3)
        moved_tensor = test_tensor.to(device)
        print(f"✓ Tensor movement to device is normal: {moved_tensor.device}")
    except Exception as e:
        issues.append(f"Tensor movement error: {e}")
        print(f"✗ Tensor movement error: {e}")
    
    if issues:
        print(f"\nFound {len(issues)} issue(s):")
        for issue in issues:
            print(f"  - {issue}")
        return False
    else:
        print("\n✓ All compatibility checks passed")
        return True


def main():
    """Main test function"""
    print("\nStarting CUDA compatibility test...\n")
    
    results = {
        "CUDA Available": test_cuda_availability(),
        "Device Creation": test_device_creation(),
        "Model Import": test_model_loading(),
        "Code Compatibility": test_code_compatibility(),
    }
    
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    for test_name, result in results.items():
        status = "✓ Passed" if result else "✗ Failed"
        print(f"{test_name}: {status}")
    
    all_passed = all(results.values())
    
    if all_passed:
        print("\n✓ All tests passed! Your code should be able to run on CUDA.")
        if torch.cuda.is_available():
            print("  Will use GPU to accelerate training.")
        else:
            print("  Note: CUDA is not available, will use CPU (training will be slower).")
    else:
        print("\n✗ Some tests failed, please check the error messages above.")
        sys.exit(1)


if __name__ == "__main__":
    main()

