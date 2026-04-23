"""
CycleGAN: Quick Demo for First-Time Training
Run this to verify setup and train on sample data
"""

import torch
import sys
from pathlib import Path

# Test imports
print("Testing imports...")
try:
    from models import CycleGANGenerator, CycleGANDiscriminator, initialize_weights
    print("✓ Models imported successfully")
except ImportError as e:
    print(f"✗ Error importing models: {e}")
    sys.exit(1)

try:
    from losses import CycleGANLoss
    print("✓ Losses imported successfully")
except ImportError as e:
    print(f"✗ Error importing losses: {e}")
    sys.exit(1)

try:
    from dataset import UnpairedImageDataset
    print("✓ Dataset imported successfully")
except ImportError as e:
    print(f"✗ Error importing dataset: {e}")
    sys.exit(1)

print("\n" + "="*60)
print("SETUP VERIFICATION")
print("="*60)

# Check GPU availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n✓ Device: {device}")

if device.type == 'cuda':
    print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
    print(f"✓ CUDA available memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# Test model creation
print("\nCreating models...")
try:
    gen_ab = CycleGANGenerator().to(device)
    gen_ba = CycleGANGenerator().to(device)
    disc_a = CycleGANDiscriminator().to(device)
    disc_b = CycleGANDiscriminator().to(device)
    
    # Count parameters
    params_g = sum(p.numel() for p in gen_ab.parameters())
    params_d = sum(p.numel() for p in disc_a.parameters())
    
    print(f"✓ Generator created: {params_g:,} parameters")
    print(f"✓ Discriminator created: {params_d:,} parameters")
    
except Exception as e:
    print(f"✗ Error creating models: {e}")
    sys.exit(1)

# Test forward pass
print("\nTesting forward pass...")
try:
    dummy_input = torch.randn(2, 3, 256, 256).to(device)
    
    # Generator
    gen_output = gen_ab(dummy_input)
    assert gen_output.shape == (2, 3, 256, 256), f"Generator output shape mismatch: {gen_output.shape}"
    print(f"✓ Generator output: {gen_output.shape}")
    
    # Discriminator
    disc_output = disc_a(gen_output)
    assert disc_output.dim() == 4, f"Discriminator output should be 4D"
    print(f"✓ Discriminator output: {disc_output.shape}")
    
except Exception as e:
    print(f"✗ Error in forward pass: {e}")
    sys.exit(1)

# Test loss computation
print("\nTesting losses...")
try:
    loss_fn = CycleGANLoss(lambda_cycle=10.0, lambda_identity=5.0, device=device)
    
    real_a = torch.randn(2, 3, 256, 256).to(device)
    real_b = torch.randn(2, 3, 256, 256).to(device)
    fake_b = torch.randn(2, 3, 256, 256).to(device)
    fake_a = torch.randn(2, 3, 256, 256).to(device)
    
    # Test cycle loss
    cycle_loss = loss_fn.cycle_consistency_loss(real_a, fake_a)
    print(f"✓ Cycle loss computed: {cycle_loss.item():.6f}")
    
    # Test discriminator loss
    disc_loss = loss_fn.discriminator_loss(disc_a, real_a, fake_a)
    print(f"✓ Discriminator loss computed: {disc_loss.item():.6f}")
    
    # Test generator loss
    gen_loss = loss_fn.generator_adversarial_loss(disc_a, fake_a)
    print(f"✓ Generator adversarial loss computed: {gen_loss.item():.6f}")
    
except Exception as e:
    print(f"✗ Error computing losses: {e}")
    sys.exit(1)

print("\n" + "="*60)
print("SETUP COMPLETE ✓")
print("="*60)

# Print next steps
print("\n📋 NEXT STEPS:\n")

print("1. PREPARE DATASET")
print("   Create directory structure:")
print("   data/")
print("   ├── trainA/  (Domain A images)")
print("   └── trainB/  (Domain B images)")
print()

print("2. DOWNLOAD DATASET (Optional)")
print("   Horse2Zebra: http://efrosgans.eecs.berkeley.edu/cyclegan/datasets/")
print()

print("3. RUN TRAINING")
print("   Command:")
print("   python train.py --dir_a data/trainA --dir_b data/trainB --epochs 100")
print()

print("4. MONITOR TRAINING")
print("   tensorboard --logdir runs/cyclegan")
print()

print("5. EVALUATE RESULTS")
print("   Results saved in: checkpoints/")
print("   Use inference.py for translation")
print()

print("="*60)
print("All systems ready! Start training: ")
print("python train.py --dir_a data/trainA --dir_b data/trainB --epochs 100")
print("="*60)
