"""
CycleGAN Loss Functions:
1. Adversarial Loss (GAN loss)
2. Cycle Consistency Loss ⭐
3. Identity Loss (optional)
"""

import torch
import torch.nn as nn


class CycleGANLoss:
    """
    Unified loss computation for CycleGAN
    
    Total Loss = L_GAN + λ_cycle * L_cycle + λ_identity * L_identity
    """
    
    def __init__(self, lambda_cycle=10.0, lambda_identity=5.0, device='cpu'):
        """
        Args:
            lambda_cycle: Weight for cycle consistency loss (typically 10)
            lambda_identity: Weight for identity loss (typically 5)
            device: 'cuda' or 'cpu'
        """
        self.lambda_cycle = lambda_cycle
        self.lambda_identity = lambda_identity
        self.device = device
        
        # Loss functions
        self.criterion_gan = nn.MSELoss()          # For discriminator
        self.criterion_cycle = nn.L1Loss()         # For cycle consistency
        self.criterion_identity = nn.L1Loss()      # For identity mapping
    
    def discriminator_loss(self, discriminator, real_images, fake_images):
        """
        Discriminator adversarial loss
        
        Discriminator wants to:
        - Give high score (1) to real images
        - Give low score (0) to fake images
        
        Args:
            discriminator: nn.Module (D_A or D_B)
            real_images: Real images from domain (batch_size, 3, 256, 256)
            fake_images: Generated images (batch_size, 3, 256, 256)
        
        Returns:
            Discriminator loss (scalar)
        """
        # Real images should get high scores
        real_output = discriminator(real_images)
        loss_real = self.criterion_gan(real_output, torch.ones_like(real_output))
        
        # Fake images should get low scores
        fake_output = discriminator(fake_images.detach())  # Detach to not affect generator
        loss_fake = self.criterion_gan(fake_output, torch.zeros_like(fake_output))
        
        # Total discriminator loss (average)
        return (loss_real + loss_fake) * 0.5
    
    def generator_adversarial_loss(self, discriminator, fake_images):
        """
        Generator adversarial loss
        
        Generator wants to fool discriminator into thinking fakes are real.
        Goal: Make discriminator output ≈ 1 (thinks image is real)
        
        Args:
            discriminator: nn.Module (D_A or D_B)
            fake_images: Generated images
        
        Returns:
            Generator adversarial loss (scalar)
        """
        fake_output = discriminator(fake_images)
        return self.criterion_gan(fake_output, torch.ones_like(fake_output))
    
    def cycle_consistency_loss(self, original, reconstructed):
        """
        Cycle Consistency Loss ⭐ (Key innovation of CycleGAN)
        
        Ensures A→B→A and B→A→B are invertible transformations
        
        L_cycle = ||G_BA(G_AB(x_A)) - x_A||_1 + ||G_AB(G_BA(x_B)) - x_B||_1
        
        Args:
            original: Original images (batch_size, 3, H, W)
            reconstructed: Reconstructed images after cycle (same shape)
        
        Returns:
            Cycle consistency loss (scalar)
        
        Intuition:
            - If A→B translation is meaningful, B→A should undo it perfectly
            - Prevents generator from ignoring input (mode collapse)
            - Forces preservation of content while changing style
        """
        return self.criterion_cycle(original, reconstructed)
    
    def identity_loss(self, generator, original):
        """
        Identity Loss (optional enhancement)
        
        If generator receives image from same domain, output should match input.
        
        L_identity = ||G_B2A(x_A) - x_A||_1
        
        Args:
            generator: nn.Module (Generator)
            original: Images from same domain as generator output (batch_size, 3, H, W)
        
        Returns:
            Identity loss (scalar)
        
        Purpose:
            - Preserve color/lighting when translating within domain
            - Reduces color shift artifacts
            - Optional but improves visual quality
        """
        return self.criterion_identity(generator(original), original)
    
    def compute_generator_loss(self, gen_ab, gen_ba, disc_a, disc_b,
                             real_a, real_b):
        """
        Compute full generator loss (adversarial + cycle + identity)
        
        Args:
            gen_ab: Generator A→B
            gen_ba: Generator B→A
            disc_a: Discriminator for domain A
            disc_b: Discriminator for domain B
            real_a: Real images from domain A
            real_b: Real images from domain B
        
        Returns:
            Dict with all loss components and total loss
        """
        # ========== FORWARD PASS ==========
        # Translation
        fake_b = gen_ab(real_a)  # A→B
        fake_a = gen_ba(real_b)  # B→A
        
        # Cycle reconstruction
        recovered_a = gen_ba(fake_b)  # A→B→A (should match real_a)
        recovered_b = gen_ab(fake_a)  # B→A→B (should match real_b)
        
        # ========== LOSS COMPUTATION ==========
        
        # 1. Adversarial Losses
        loss_gan_ab = self.generator_adversarial_loss(disc_b, fake_b)
        loss_gan_ba = self.generator_adversarial_loss(disc_a, fake_a)
        loss_gan_total = loss_gan_ab + loss_gan_ba
        
        # 2. Cycle Consistency Losses
        loss_cycle_a = self.cycle_consistency_loss(real_a, recovered_a)
        loss_cycle_b = self.cycle_consistency_loss(real_b, recovered_b)
        loss_cycle_total = (loss_cycle_a + loss_cycle_b) * self.lambda_cycle
        
        # 3. Identity Losses
        loss_identity_a = self.identity_loss(gen_ba, real_a)
        loss_identity_b = self.identity_loss(gen_ab, real_b)
        loss_identity_total = (loss_identity_a + loss_identity_b) * self.lambda_identity
        
        # 4. Total Generator Loss
        loss_generator = loss_gan_total + loss_cycle_total + loss_identity_total
        
        return {
            'loss_g': loss_generator,
            'loss_gan': loss_gan_total,
            'loss_gan_ab': loss_gan_ab,
            'loss_gan_ba': loss_gan_ba,
            'loss_cycle': loss_cycle_total,
            'loss_cycle_a': loss_cycle_a,
            'loss_cycle_b': loss_cycle_b,
            'loss_identity': loss_identity_total,
            'loss_identity_a': loss_identity_a,
            'loss_identity_b': loss_identity_b,
        }, fake_b, fake_a, recovered_a, recovered_b
    
    def compute_discriminator_loss(self, disc_a, disc_b, real_a, real_b,
                                   fake_a, fake_b):
        """
        Compute discriminator losses for both domains
        
        Args:
            disc_a: Discriminator for domain A
            disc_b: Discriminator for domain B
            real_a, real_b: Real images
            fake_a, fake_b: Generated images
        
        Returns:
            Dict with discriminator loss components and total loss
        """
        # Discriminator A: real_a vs fake_a
        loss_d_a = self.discriminator_loss(disc_a, real_a, fake_a)
        
        # Discriminator B: real_b vs fake_b
        loss_d_b = self.discriminator_loss(disc_b, real_b, fake_b)
        
        # Total discriminator loss (average)
        loss_d_total = (loss_d_a + loss_d_b) * 0.5
        
        return {
            'loss_d': loss_d_total,
            'loss_d_a': loss_d_a,
            'loss_d_b': loss_d_b,
        }


# ==================== LOSS WEIGHTING ANALYSIS ====================
"""
λ_cycle = 10.0  (Heavy weight on cycle loss)
  Why? 
  - Cycle consistency is what makes unpaired learning work
  - Without it: generator ignores input, all outputs look the same (mode collapse)
  - With it: content is preserved, style is changed

λ_identity = 5.0  (Moderate weight on identity loss)
  Why?
  - Improves color/lighting preservation
  - Reduces color shift artifacts (e.g., blue→red artifacts)
  - Optional but highly recommended

λ_gan = 1.0  (Default GAN loss)
  Why?
  - Ensures realism of generated images
  - Balanced with cycle loss to prevent over-smoothing
"""


if __name__ == "__main__":
    print("Testing loss functions...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss_fn = CycleGANLoss(lambda_cycle=10.0, lambda_identity=5.0, device=device)
    
    # Create dummy data
    batch_size = 2
    real_a = torch.randn(batch_size, 3, 256, 256, device=device)
    real_b = torch.randn(batch_size, 3, 256, 256, device=device)
    fake_a = torch.randn(batch_size, 3, 256, 256, device=device)
    fake_b = torch.randn(batch_size, 3, 256, 256, device=device)
    
    print(f"\n✓ Cycle consistency loss: {loss_fn.cycle_consistency_loss(real_a, fake_a):.4f}")
    print(f"✓ Identity loss: {loss_fn.identity_loss(torch.nn.Identity(), real_a):.4f}")
    
    print("\n✓ Loss functions initialized successfully!")
