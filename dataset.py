"""
CycleGAN Dataset: Load unpaired images from two domains
No alignment required - images loaded randomly
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from pathlib import Path
from PIL import Image
import random


class UnpairedImageDataset(Dataset):
    """
    Load unpaired images from two separate domains (A and B)
    
    Key Feature: No alignment required!
    - Images from domainA/ and domainB/ loaded independently
    - Random pairing during training enables unsupervised learning
    
    Example:
    - domainA/: 1000 horse images
    - domainB/: 1500 zebra images
    - Training loops through max(1000, 1500) = 1500 batches
    - Each batch: random horse + random zebra
    """
    def __init__(self, dir_a, dir_b, img_size=256, mode='train'):
        """
        Args:
            dir_a: Path to domain A images (e.g., '/data/horse')
            dir_b: Path to domain B images (e.g., '/data/zebra')
            img_size: Resize all images to (img_size, img_size)
            mode: 'train' or 'test' (affects augmentation)
        """
        self.dir_a = Path(dir_a)
        self.dir_b = Path(dir_b)
        
        # Collect all image paths
        self.images_a = sorted(self.dir_a.glob("*.jpg")) + \
                       sorted(self.dir_a.glob("*.JPG")) + \
                       sorted(self.dir_a.glob("*.png")) + \
                       sorted(self.dir_a.glob("*.PNG"))
        
        self.images_b = sorted(self.dir_b.glob("*.jpg")) + \
                       sorted(self.dir_b.glob("*.JPG")) + \
                       sorted(self.dir_b.glob("*.png")) + \
                       sorted(self.dir_b.glob("*.PNG"))
        
        # Verify datasets not empty
        assert len(self.images_a) > 0, f"No images found in {dir_a}"
        assert len(self.images_b) > 0, f"No images found in {dir_b}"
        
        print(f"✓ Domain A: {len(self.images_a)} images")
        print(f"✓ Domain B: {len(self.images_b)} images")
        
        # Data transforms
        if mode == 'train':
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),  # 50% chance flip
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.5, 0.5, 0.5),
                    std=(0.5, 0.5, 0.5)
                )
            ])
        else:  # test/validation
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.5, 0.5, 0.5),
                    std=(0.5, 0.5, 0.5)
                )
            ])
    
    def __len__(self):
        """Epoch length = max(len(A), len(B))"""
        return max(len(self.images_a), len(self.images_b))
    
    def __getitem__(self, idx):
        """
        Get random image from each domain
        Note: idx is ignored in favor of random sampling
        """
        # Load image from A (cycling if idx >= len)
        img_path_a = self.images_a[idx % len(self.images_a)]
        img_a = Image.open(img_path_a).convert('RGB')
        
        # Load DIFFERENT random image from B
        idx_b = random.randint(0, len(self.images_b) - 1)
        img_path_b = self.images_b[idx_b]
        img_b = Image.open(img_path_b).convert('RGB')
        
        # Transform
        img_a = self.transform(img_a)
        img_b = self.transform(img_b)
        
        return {
            'A': img_a,
            'B': img_b,
            'path_A': str(img_path_a),
            'path_B': str(img_path_b)
        }


class PairedImageDataset(Dataset):
    """
    Load paired images (for baseline comparison with Pix2Pix)
    
    Assumes directory structure:
    /data/
      train/
        A/  (1000 images)
        B/  (1000 aligned images)
    """
    def __init__(self, dir_paired, img_size=256):
        """
        Args:
            dir_paired: Path to paired images directory
            img_size: Resize to (img_size, img_size)
        """
        self.dir_a = Path(dir_paired) / 'A'
        self.dir_b = Path(dir_paired) / 'B'
        
        self.images_a = sorted(self.dir_a.glob("*.jpg"))
        self.images_b = sorted(self.dir_b.glob("*.jpg"))
        
        assert len(self.images_a) == len(self.images_b), \
            f"Paired dataset size mismatch: {len(self.images_a)} != {len(self.images_b)}"
        
        print(f"✓ Paired dataset: {len(self.images_a)} image pairs")
        
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
    
    def __len__(self):
        return len(self.images_a)
    
    def __getitem__(self, idx):
        img_a = Image.open(self.images_a[idx]).convert('RGB')
        img_b = Image.open(self.images_b[idx]).convert('RGB')
        
        return {
            'A': self.transform(img_a),
            'B': self.transform(img_b)
        }


def get_dataloaders(dir_a, dir_b, batch_size=1, num_workers=0, mode='train'):
    """
    Create dataloaders for CycleGAN training
    
    Args:
        dir_a: Domain A directory
        dir_b: Domain B directory
        batch_size: Batch size (typically 1-4 for GANs)
        num_workers: Parallel data loading
        mode: 'train' or 'test'
    
    Returns:
        DataLoader for unpaired images
    """
    dataset = UnpairedImageDataset(dir_a, dir_b, mode=mode)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(mode == 'train'),
        num_workers=num_workers,
        drop_last=(mode == 'train')  # Drop incomplete batches during training
    )
    
    return dataloader


if __name__ == "__main__":
    """
    Test dataset loading
    
    Expected directory structure:
    data/
      horse/
        image1.jpg
        image2.jpg
        ...
      zebra/
        image1.jpg
        image2.jpg
        ...
    """
    
    # Test paths (modify to your dataset location)
    dir_a = "data/horse"
    dir_b = "data/zebra"
    
    print("Creating dataset...")
    dataset = UnpairedImageDataset(dir_a, dir_b, img_size=256, mode='train')
    
    print("\nCreating dataloader...")
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0
    )
    
    print("\nTesting batch loading...")
    for batch_idx, batch in enumerate(dataloader):
        img_a = batch['A']
        img_b = batch['B']
        
        print(f"Batch {batch_idx}:")
        print(f"  Image A shape: {img_a.shape}  (should be [2, 3, 256, 256])")
        print(f"  Image B shape: {img_b.shape}  (should be [2, 3, 256, 256])")
        
        # Test one batch
        if batch_idx == 0:
            break
    
    print("\n✓ Dataset initialized successfully!")
