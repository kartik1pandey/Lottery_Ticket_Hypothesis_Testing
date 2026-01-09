"""
Test script to verify the Early Ticket Hypothesis experiment setup
"""

import torch
from config import Config
from models import ResNet18, get_model_parameters
from data_loader import get_cifar100_loaders
from pruning import random_mask, magnitude_mask, get_sparsity

def test_setup():
    """Test basic functionality of all components"""
    print("Testing Early Ticket Hypothesis Experiment Setup")
    print("="*50)
    
    # Test config
    config = Config()
    print(f"✓ Config loaded: {config.DATASET} + {config.MODEL}")
    print(f"  Device: {config.DEVICE}")
    print(f"  Checkpoints: {config.CHECKPOINT_PERCENTAGES}%")
    print(f"  Sparsity levels: {[int(s*100) for s in config.SPARSITY_LEVELS]}%")
    
    # Test model
    model = ResNet18(num_classes=config.NUM_CLASSES)
    total_params = get_model_parameters(model)
    print(f"✓ Model created: {total_params:,} parameters")
    
    # Test data loader
    try:
        train_loader, test_loader = get_cifar100_loaders(
            batch_size=32,  # Small batch for testing
            num_workers=0   # No multiprocessing for testing
        )
        print(f"✓ Data loaders created: {len(train_loader)} train batches, {len(test_loader)} test batches")
        
        # Test a batch
        data, target = next(iter(train_loader))
        print(f"  Batch shape: {data.shape}, Labels: {target.shape}")
        
    except Exception as e:
        print(f"✗ Data loader error: {e}")
        print("  Note: CIFAR-100 will be downloaded on first run")
    
    # Test pruning methods
    model = model.to(config.DEVICE)
    
    # Test random mask
    random_mask_50 = random_mask(model, 0.5, config.DEVICE)
    print(f"✓ Random mask created: {len(random_mask_50)} layers")
    
    # Test magnitude mask
    magnitude_mask_50 = magnitude_mask(model, 0.5, config.DEVICE)
    print(f"✓ Magnitude mask created: {len(magnitude_mask_50)} layers")
    
    # Test sparsity calculation
    from pruning import apply_mask
    apply_mask(model, random_mask_50)
    sparsity = get_sparsity(model)
    print(f"✓ Sparsity calculation: {sparsity:.1%}")
    
    # Test experiment matrix calculation
    total_experiments = (len(config.CHECKPOINT_PERCENTAGES) * 
                        len(config.SPARSITY_LEVELS) * 
                        len(config.MASK_METHODS) * 
                        len(config.REGIMES)) + 1
    
    print(f"\n📊 Experiment Matrix:")
    print(f"  Checkpoints: {len(config.CHECKPOINT_PERCENTAGES)}")
    print(f"  Sparsity levels: {len(config.SPARSITY_LEVELS)}")
    print(f"  Mask methods: {len(config.MASK_METHODS)}")
    print(f"  Regimes: {len(config.REGIMES)}")
    print(f"  Total experiments: {total_experiments}")
    
    estimated_time_per_exp = 10  # minutes (rough estimate)
    total_time_hours = (total_experiments * estimated_time_per_exp) / 60
    print(f"  Estimated time: ~{total_time_hours:.1f} hours")
    
    print("\n✅ Setup test completed successfully!")
    print("\nTo run the full experiment:")
    print("  python experiment_runner.py")
    
    return True

if __name__ == "__main__":
    test_setup()