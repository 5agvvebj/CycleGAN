"""
CycleGAN Main Training Script
Complete end-to-end training pipeline
"""

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import numpy as np
from tqdm import tqdm
import argparse
import json

from models import CycleGANGenerator, CycleGANDiscriminator, initialize_weights
from dataset import get_dataloaders
from losses import CycleGANLoss
from metrics import EvaluationMetrics


class CycleGANTrainer:
    """
    CycleGAN Trainer: Complete training pipeline
    
    Handles:
    - Model initialization
    - Training loop with adversarial + cycle loss
    - Validation and metrics computation
    - Checkpoint saving/loading
    - Tensorboard logging
    """
    
    def __init__(self, device='cpu', lr=0.0002, beta1=0.5, beta2=0.999,
                 lambda_cycle=10.0, lambda_identity=5.0):
        """
        Args:
            device: 'cuda' or 'cpu'
            lr: Learning rate for optimizers
            beta1, beta2: Adam optimizer parameters
            lambda_cycle: Weight for cycle consistency loss
            lambda_identity: Weight for identity loss
        """
        self.device = device
        
        print("Initializing models...")
        
        # Initialize generators and discriminators
        self.generator_ab = CycleGANGenerator(in_channels=3, out_channels=3).to(device)
        self.generator_ba = CycleGANGenerator(in_channels=3, out_channels=3).to(device)
        self.discriminator_a = CycleGANDiscriminator(in_channels=3).to(device)
        self.discriminator_b = CycleGANDiscriminator(in_channels=3).to(device)
        
        # Initialize weights
        initialize_weights(self.generator_ab, 'normal', gain=0.02)
        initialize_weights(self.generator_ba, 'normal', gain=0.02)
        initialize_weights(self.discriminator_a, 'normal', gain=0.02)
        initialize_weights(self.discriminator_b, 'normal', gain=0.02)
        
        # Optimizers
        self.optimizer_g = optim.Adam(
            list(self.generator_ab.parameters()) + list(self.generator_ba.parameters()),
            lr=lr, betas=(beta1, beta2)
        )
        self.optimizer_d = optim.Adam(
            list(self.discriminator_a.parameters()) + list(self.discriminator_b.parameters()),
            lr=lr, betas=(beta1, beta2)
        )
        
        # Learning rate schedulers (decay over time)
        self.scheduler_g = optim.lr_scheduler.LambdaLR(
            self.optimizer_g,
            lr_lambda=lambda epoch: 1.0 if epoch < 100 else (200 - epoch) / 100
        )
        self.scheduler_d = optim.lr_scheduler.LambdaLR(
            self.optimizer_d,
            lr_lambda=lambda epoch: 1.0 if epoch < 100 else (200 - epoch) / 100
        )
        
        # Loss functions
        self.loss_fn = CycleGANLoss(lambda_cycle=lambda_cycle, 
                                    lambda_identity=lambda_identity, 
                                    device=device)
        
        # Metrics
        self.metrics = EvaluationMetrics(device=device)
        
        # Tensorboard
        self.writer = SummaryWriter(log_dir='runs/cyclegan')
        
        # Training history
        self.history = {
            'loss_g': [],
            'loss_d': [],
            'loss_cycle': [],
            'fid': []
        }
    
    def train_step(self, real_a, real_b):
        """
        Single training step (one batch)
        
        Args:
            real_a: Real images from domain A (batch_size, 3, H, W)
            real_b: Real images from domain B (batch_size, 3, H, W)
        
        Returns:
            Dict with loss values
        """
        real_a = real_a.to(self.device)
        real_b = real_b.to(self.device)
        
        # ========== GENERATOR UPDATE ==========
        self.optimizer_g.zero_grad()
        
        # Compute generator losses
        loss_dict, fake_b, fake_a, recovered_a, recovered_b = \
            self.loss_fn.compute_generator_loss(
                self.generator_ab, self.generator_ba,
                self.discriminator_a, self.discriminator_b,
                real_a, real_b
            )
        
        # Backward pass
        loss_dict['loss_g'].backward()
        self.optimizer_g.step()
        
        # ========== DISCRIMINATOR UPDATE ==========
        self.optimizer_d.zero_grad()
        
        # Compute discriminator losses
        disc_loss_dict = self.loss_fn.compute_discriminator_loss(
            self.discriminator_a, self.discriminator_b,
            real_a, real_b, fake_a, fake_b
        )
        
        # Backward pass
        disc_loss_dict['loss_d'].backward()
        self.optimizer_d.step()
        
        # Combine losses for logging
        loss_dict.update(disc_loss_dict)
        
        return loss_dict
    
    def validate(self, val_dataloader, num_samples=100):
        """
        Validate on validation set
        
        Args:
            val_dataloader: DataLoader for validation
            num_samples: Number of samples for FID computation
        
        Returns:
            Dict with validation metrics
        """
        self.generator_ab.eval()
        self.generator_ba.eval()
        
        real_a_list = []
        fake_b_list = []
        real_b_list = []
        fake_a_list = []
        
        with torch.no_grad():
            for i, batch in enumerate(val_dataloader):
                if i * batch['A'].size(0) >= num_samples:
                    break
                
                real_a = batch['A'].to(self.device)
                real_b = batch['B'].to(self.device)
                
                fake_b = self.generator_ab(real_a)
                fake_a = self.generator_ba(real_b)
                
                real_a_list.append(real_a.cpu())
                fake_b_list.append(fake_b.cpu())
                real_b_list.append(real_b.cpu())
                fake_a_list.append(fake_a.cpu())
        
        # Concatenate
        real_a_all = torch.cat(real_a_list, dim=0)
        fake_b_all = torch.cat(fake_b_list, dim=0)
        real_b_all = torch.cat(real_b_list, dim=0)
        fake_a_all = torch.cat(fake_a_list, dim=0)
        
        # Denormalize for metrics (inception expects [0, 1])
        real_a_norm = (real_a_all + 1) / 2
        fake_b_norm = (fake_b_all + 1) / 2
        real_b_norm = (real_b_all + 1) / 2
        fake_a_norm = (fake_a_all + 1) / 2
        
        # Compute FID
        fid_a2b = self.metrics.evaluate_batch(real_b_norm, fake_b_norm)['fid']
        fid_b2a = self.metrics.evaluate_batch(real_a_norm, fake_a_norm)['fid']
        fid_avg = (fid_a2b + fid_b2a) / 2
        
        self.generator_ab.train()
        self.generator_ba.train()
        
        return {
            'fid_a2b': fid_a2b,
            'fid_b2a': fid_b2a,
            'fid_avg': fid_avg
        }
    
    def train(self, train_dataloader, val_dataloader, num_epochs=100, 
              save_interval=10, log_interval=50):
        """
        Full training loop
        
        Args:
            train_dataloader: Training data loader
            val_dataloader: Validation data loader
            num_epochs: Number of training epochs
            save_interval: Save checkpoint every N epochs
            log_interval: Log metrics every N batches
        """
        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Total batches per epoch: {len(train_dataloader)}")
        
        # Create checkpoint directory
        Path('checkpoints').mkdir(exist_ok=True)
        
        global_step = 0
        
        for epoch in range(num_epochs):
            print(f"\n{'='*60}")
            print(f"Epoch [{epoch+1}/{num_epochs}]")
            print(f"{'='*60}")
            
            # Training
            self.generator_ab.train()
            self.generator_ba.train()
            self.discriminator_a.train()
            self.discriminator_b.train()
            
            epoch_losses = {
                'loss_g': 0,
                'loss_d': 0,
                'loss_cycle': 0
            }
            
            pbar = tqdm(train_dataloader, desc="Training")
            for batch_idx, batch in enumerate(pbar):
                real_a = batch['A']
                real_b = batch['B']
                
                # Train step
                losses = self.train_step(real_a, real_b)
                
                # Accumulate losses
                for key in epoch_losses:
                    if key in losses:
                        epoch_losses[key] += losses[key].item() if hasattr(losses[key], 'item') else losses[key]
                
                # Log to tensorboard
                if (batch_idx + 1) % log_interval == 0:
                    self.writer.add_scalar('Loss/Generator', losses['loss_g'].item(), global_step)
                    self.writer.add_scalar('Loss/Discriminator', losses['loss_d'].item(), global_step)
                    self.writer.add_scalar('Loss/Cycle', losses['loss_cycle'].item(), global_step)
                
                # Update progress bar
                pbar.set_postfix({
                    'loss_g': losses['loss_g'].item(),
                    'loss_d': losses['loss_d'].item(),
                    'loss_cycle': losses['loss_cycle'].item()
                })
                
                global_step += 1
            
            # Average losses
            num_batches = len(train_dataloader)
            epoch_losses = {k: v / num_batches for k, v in epoch_losses.items()}
            
            print(f"Training Loss_G: {epoch_losses['loss_g']:.4f}")
            print(f"Training Loss_D: {epoch_losses['loss_d']:.4f}")
            print(f"Training Loss_Cycle: {epoch_losses['loss_cycle']:.4f}")
            
            # Validation
            print("\nValidating...")
            val_metrics = self.validate(val_dataloader)
            
            print(f"Validation FID (A→B): {val_metrics['fid_a2b']:.2f}")
            print(f"Validation FID (B→A): {val_metrics['fid_b2a']:.2f}")
            print(f"Validation FID (Avg): {val_metrics['fid_avg']:.2f}")
            
            # Log to tensorboard
            self.writer.add_scalar('Validation/FID_Average', val_metrics['fid_avg'], epoch)
            
            # Store history
            self.history['loss_g'].append(epoch_losses['loss_g'])
            self.history['loss_d'].append(epoch_losses['loss_d'])
            self.history['loss_cycle'].append(epoch_losses['loss_cycle'])
            self.history['fid'].append(val_metrics['fid_avg'])
            
            # Save checkpoint
            if (epoch + 1) % save_interval == 0:
                self.save_checkpoint(f'checkpoints/cyclegan_epoch_{epoch+1}.pth')
                print(f"✓ Checkpoint saved: cyclegan_epoch_{epoch+1}.pth")
            
            # Learning rate scheduling
            self.scheduler_g.step()
            self.scheduler_d.step()
        
        print("\n" + "="*60)
        print("Training completed!")
        print("="*60)
        
        # Save final history
        with open('training_history.json', 'w') as f:
            json.dump(self.history, f, indent=4)
    
    def save_checkpoint(self, path):
        """Save model checkpoint"""
        torch.save({
            'generator_ab': self.generator_ab.state_dict(),
            'generator_ba': self.generator_ba.state_dict(),
            'discriminator_a': self.discriminator_a.state_dict(),
            'discriminator_b': self.discriminator_b.state_dict(),
            'optimizer_g': self.optimizer_g.state_dict(),
            'optimizer_d': self.optimizer_d.state_dict(),
        }, path)
    
    def load_checkpoint(self, path):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.generator_ab.load_state_dict(checkpoint['generator_ab'])
        self.generator_ba.load_state_dict(checkpoint['generator_ba'])
        self.discriminator_a.load_state_dict(checkpoint['discriminator_a'])
        self.discriminator_b.load_state_dict(checkpoint['discriminator_b'])
        self.optimizer_g.load_state_dict(checkpoint['optimizer_g'])
        self.optimizer_d.load_state_dict(checkpoint['optimizer_d'])
        print(f"✓ Checkpoint loaded: {path}")


def main():
    parser = argparse.ArgumentParser(description='CycleGAN Training')
    parser.add_argument('--dir_a', type=str, required=True, help='Path to domain A')
    parser.add_argument('--dir_b', type=str, required=True, help='Path to domain B')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.0002, help='Learning rate')
    parser.add_argument('--device', type=str, default='cuda', help='Device: cuda or cpu')
    parser.add_argument('--resume', type=str, default=None, help='Checkpoint to resume from')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create data loaders
    print("\nLoading dataset...")
    train_dataloader = get_dataloaders(args.dir_a, args.dir_b, 
                                       batch_size=args.batch_size, mode='train')
    val_dataloader = get_dataloaders(args.dir_a, args.dir_b, 
                                     batch_size=1, mode='test')
    
    # Initialize trainer
    trainer = CycleGANTrainer(device=device, lr=args.lr)
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train(train_dataloader, val_dataloader, 
                  num_epochs=args.epochs, save_interval=10, log_interval=50)


if __name__ == "__main__":
    main()
