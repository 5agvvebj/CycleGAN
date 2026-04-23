"""Create demo dataset for quick training test"""
import os
from PIL import Image
import numpy as np

# Create dataset directories
os.makedirs('data/trainA', exist_ok=True)
os.makedirs('data/trainB', exist_ok=True)

print("Creating demo dataset...")

# Generate 50 demo images for each domain
np.random.seed(42)
for i in range(50):
    # Domain A: Reddish/warmer images
    img_a = np.random.randint(100, 200, (256, 256, 3), dtype=np.uint8)
    img_a[:, :, 0] = np.clip(img_a[:, :, 0] + 80, 0, 255)  # Red channel boost
    Image.fromarray(img_a).save(f'data/trainA/image_{i:03d}.jpg')
    
    # Domain B: Bluish/cooler images
    img_b = np.random.randint(100, 200, (256, 256, 3), dtype=np.uint8)
    img_b[:, :, 2] = np.clip(img_b[:, :, 2] + 80, 0, 255)  # Blue channel boost
    Image.fromarray(img_b).save(f'data/trainB/image_{i:03d}.jpg')
    
    if (i+1) % 10 == 0:
        print(f"  ✓ Created {i+1}/50 pairs...")

print("\n✅ Demo dataset created!")
print("   Domain A (Reddish): data/trainA/ (50 images)")
print("   Domain B (Bluish): data/trainB/ (50 images)")
