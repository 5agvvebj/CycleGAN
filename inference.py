"""
CycleGAN Inference & Visualization
Generate translations and create comparison visualizations
"""

import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from torchvision import transforms

from models import CycleGANGenerator


class CycleGANInference:
    """
    Inference pipeline for CycleGAN
    
    Load trained model and generate translations
    """
    
    def __init__(self, checkpoint_path, device='cpu'):
        """
        Args:
            checkpoint_path: Path to saved checkpoint
            device: 'cuda' or 'cpu'
        """
        self.device = device
        
        # Initialize generators
        self.generator_ab = CycleGANGenerator().to(device)
        self.generator_ba = CycleGANGenerator().to(device)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        self.generator_ab.load_state_dict(checkpoint['generator_ab'])
        self.generator_ba.load_state_dict(checkpoint['generator_ba'])
        
        self.generator_ab.eval()
        self.generator_ba.eval()
        
        # Image transform
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])
        
        print(f"✓ Model loaded from {checkpoint_path}")
    
    def translate_image(self, image_path, direction='a2b'):
        """
        Translate single image
        
        Args:
            image_path: Path to input image
            direction: 'a2b' (A→B) or 'b2a' (B→A)
        
        Returns:
            Translated image (PIL Image)
        """
        # Load and transform image
        img = Image.open(image_path).convert('RGB')
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)
        
        # Translate
        with torch.no_grad():
            if direction == 'a2b':
                translated = self.generator_ab(img_tensor)
            else:  # b2a
                translated = self.generator_ba(img_tensor)
        
        # Denormalize and convert to PIL
        translated = (translated[0] + 1) / 2  # [-1, 1] → [0, 1]
        translated = (translated * 255).clamp(0, 255).byte()
        translated_img = transforms.ToPILImage()(translated.cpu())
        
        return translated_img, img
    
    def translate_folder(self, input_dir, output_dir, direction='a2b'):
        """
        Translate all images in a folder
        
        Args:
            input_dir: Input directory
            output_dir: Output directory for translated images
            direction: 'a2b' or 'b2a'
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.PNG']
        image_paths = [p for ext in image_extensions 
                       for p in input_dir.glob(f'*{ext}')]
        
        print(f"Found {len(image_paths)} images to translate...")
        
        for idx, image_path in enumerate(image_paths, 1):
            print(f"[{idx}/{len(image_paths)}] Processing {image_path.name}...")
            
            try:
                translated_img, original_img = self.translate_image(str(image_path), direction)
                
                # Save
                output_path = output_dir / f"translated_{image_path.name}"
                translated_img.save(str(output_path))
                
            except Exception as e:
                print(f"  ✗ Error: {e}")
        
        print(f"✓ Saved {len(image_paths)} translated images to {output_dir}")


def create_comparison_grid(original_a, translated_b, reconstructed_a,
                          original_b, translated_a, reconstructed_b,
                          save_path='comparison_grid.png'):
    """
    Create side-by-side comparison visualization
    
    Args:
        original_a, translated_b, reconstructed_a: Domain A cycle
        original_b, translated_a, reconstructed_b: Domain B cycle
        save_path: Where to save visualization
    """
    
    # Denormalize function
    def denormalize(tensor):
        if isinstance(tensor, torch.Tensor):
            tensor = (tensor + 1) / 2
            tensor = tensor.clamp(0, 1)
            tensor = (tensor * 255).byte()
            tensor = tensor.cpu()
            return transforms.ToPILImage()(tensor)
        return tensor
    
    # Convert tensors to PIL images
    img_orig_a = denormalize(original_a[0] if original_a.dim() == 4 else original_a)
    img_trans_b = denormalize(translated_b[0] if translated_b.dim() == 4 else translated_b)
    img_recov_a = denormalize(reconstructed_a[0] if reconstructed_a.dim() == 4 else reconstructed_a)
    
    img_orig_b = denormalize(original_b[0] if original_b.dim() == 4 else original_b)
    img_trans_a = denormalize(translated_a[0] if translated_a.dim() == 4 else translated_a)
    img_recov_b = denormalize(reconstructed_b[0] if reconstructed_b.dim() == 4 else reconstructed_b)
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Domain A cycle (top row)
    axes[0, 0].imshow(img_orig_a)
    axes[0, 0].set_title('Original A\n(Horse)', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(img_trans_b)
    axes[0, 1].set_title('A→B Translation\n(Generated Zebra)', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(img_recov_a)
    axes[0, 2].set_title('A→B→A Reconstruction\n(Should match original)', fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')
    
    # Domain B cycle (bottom row)
    axes[1, 0].imshow(img_orig_b)
    axes[1, 0].set_title('Original B\n(Zebra)', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(img_trans_a)
    axes[1, 1].set_title('B→A Translation\n(Generated Horse)', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(img_recov_b)
    axes[1, 2].set_title('B→A→B Reconstruction\n(Should match original)', fontsize=12, fontweight='bold')
    axes[1, 2].axis('off')
    
    # Add overall title
    fig.suptitle('CycleGAN: Cycle Consistency Visualization', 
                fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved comparison grid to {save_path}")
    plt.close()


def visualize_loss_curves(history_dict, save_path='loss_curves.png'):
    """
    Plot training loss curves
    
    Args:
        history_dict: Dict with loss histories
        save_path: Where to save plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Loss G
    if 'loss_g' in history_dict:
        axes[0, 0].plot(history_dict['loss_g'], linewidth=2)
        axes[0, 0].set_title('Generator Loss', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True, alpha=0.3)
    
    # Loss D
    if 'loss_d' in history_dict:
        axes[0, 1].plot(history_dict['loss_d'], linewidth=2, color='orange')
        axes[0, 1].set_title('Discriminator Loss', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].grid(True, alpha=0.3)
    
    # Loss Cycle
    if 'loss_cycle' in history_dict:
        axes[1, 0].plot(history_dict['loss_cycle'], linewidth=2, color='green')
        axes[1, 0].set_title('Cycle Consistency Loss', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].grid(True, alpha=0.3)
    
    # FID
    if 'fid' in history_dict:
        axes[1, 1].plot(history_dict['fid'], linewidth=2, color='red')
        axes[1, 1].set_title('FID Score (Validation)', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('FID')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].invert_yaxis()  # Lower FID is better
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved loss curves to {save_path}")
    plt.close()


if __name__ == "__main__":
    # Example usage
    print("CycleGAN Inference Module")
    print("-" * 50)
    
    # Initialize inference
    checkpoint_path = "checkpoints/cyclegan_epoch_100.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Note: Update checkpoint path to your actual checkpoint
    # inference = CycleGANInference(checkpoint_path, device=device)
    
    # Translate folder
    # inference.translate_folder(
    #     input_dir="data/test_horses",
    #     output_dir="results/translated_zebras",
    #     direction='a2b'
    # )
    
    print("\nTo use this module:")
    print("1. Update checkpoint_path to your trained model")
    print("2. Call inference.translate_image() for single images")
    print("3. Call inference.translate_folder() for batch translation")
