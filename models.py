"""
CycleGAN: Image-to-Image Translation
Models: Generator (ResNet-based) and Discriminator (PatchGAN)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================== RESIDUAL BLOCK ====================
class ResidualBlock(nn.Module):
    """
    Residual block for generator (no change in dimensions)
    Paper: Deep Residual Learning for Image Recognition
    """
    def __init__(self, in_channels, out_channels=None):
        super(ResidualBlock, self).__init__()
        out_channels = out_channels or in_channels
        
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels)
        )
    
    def forward(self, x):
        """Skip connection: output = input + conv_block(input)"""
        return x + self.conv_block(x)


# ==================== GENERATOR ====================
class CycleGANGenerator(nn.Module):
    """
    CycleGAN Generator: ResNet-based encoder-decoder
    
    Architecture:
    Input (3×256×256) 
    → Initial Conv (64 channels)
    → Downsample ×2 (128, 256 channels)
    → Residual Blocks ×9 (256 channels)
    → Upsample ×2 (128, 64 channels)
    → Output Conv (3 channels, Tanh activation)
    → Output (3×256×256)
    """
    def __init__(self, in_channels=3, out_channels=3, num_residual_blocks=9):
        super(CycleGANGenerator, self).__init__()
        
        # Initial convolution layer
        model = [
            nn.Conv2d(in_channels, 64, kernel_size=7, padding=3, bias=False),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True)
        ]
        
        # Downsampling layers (encoder)
        current_dim = 64
        for i in range(2):
            model.extend([
                nn.Conv2d(current_dim, current_dim * 2, kernel_size=3, 
                         stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(current_dim * 2),
                nn.ReLU(inplace=True)
            ])
            current_dim *= 2
        
        # Residual blocks (bottleneck)
        for i in range(num_residual_blocks):
            model.append(ResidualBlock(current_dim))
        
        # Upsampling layers (decoder)
        for i in range(2):
            model.extend([
                nn.ConvTranspose2d(current_dim, current_dim // 2, kernel_size=3,
                                 stride=2, padding=1, output_padding=1, bias=False),
                nn.InstanceNorm2d(current_dim // 2),
                nn.ReLU(inplace=True)
            ])
            current_dim //= 2
        
        # Output layer
        model.extend([
            nn.Conv2d(current_dim, out_channels, kernel_size=7, padding=3),
            nn.Tanh()  # Output in [-1, 1]
        ])
        
        self.model = nn.Sequential(*model)
    
    def forward(self, x):
        """Generate translation of input image"""
        return self.model(x)


# ==================== DISCRIMINATOR ====================
class CycleGANDiscriminator(nn.Module):
    """
    CycleGAN Discriminator: PatchGAN (70×70 receptive field)
    
    Judges 70×70 patches instead of whole image.
    
    Advantages:
    1. Fewer parameters → faster training
    2. Better for high-frequency details
    3. Works with variable input sizes
    4. Computational efficiency
    """
    def __init__(self, in_channels=3):
        super(CycleGANDiscriminator, self).__init__()
        
        def discriminator_block(in_filters, out_filters, normalize=True):
            """Build a discriminator block"""
            layers = []
            layers.append(nn.Conv2d(in_filters, out_filters, kernel_size=4,
                                   stride=2, padding=1, bias=not normalize))
            if normalize:
                layers.append(nn.InstanceNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers
        
        # Build discriminator architecture
        self.model = nn.Sequential(
            *discriminator_block(in_channels, 64, normalize=False),  # 128×128
            *discriminator_block(64, 128),                          # 64×64
            *discriminator_block(128, 256),                         # 32×32
            *discriminator_block(256, 512),                         # 16×16
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1)   # 15×15 (PatchGAN)
        )
    
    def forward(self, x):
        """
        Discriminate patches of input image
        Output: (batch_size, 1, H, W) where H,W ≈ 15×15
        """
        return self.model(x)


# ==================== INITIALIZATION ====================
def initialize_weights(model, init_type='normal', gain=0.02):
    """
    Initialize network weights
    
    Args:
        model: nn.Module to initialize
        init_type: 'normal' or 'xavier'
        gain: scaling factor for normal initialization
    """
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                nn.init.normal_(m.weight.data, 0.0, gain)
            elif init_type == 'xavier':
                nn.init.xavier_normal_(m.weight.data, gain=gain)
            
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        
        elif classname.find('BatchNorm2d') != -1:
            if hasattr(m, 'weight') and m.weight is not None:
                nn.init.normal_(m.weight.data, 1.0, gain)
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        
        elif classname.find('InstanceNorm2d') != -1:
            if hasattr(m, 'weight') and m.weight is not None:
                nn.init.constant_(m.weight.data, 1.0)
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
    
    model.apply(init_func)


if __name__ == "__main__":
    # Test model initialization
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create models
    generator = CycleGANGenerator().to(device)
    discriminator = CycleGANDiscriminator().to(device)
    
    # Initialize weights
    initialize_weights(generator, 'normal', gain=0.02)
    initialize_weights(discriminator, 'normal', gain=0.02)
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 256, 256).to(device)
    
    gen_output = generator(dummy_input)
    disc_output = discriminator(gen_output)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Generator output shape: {gen_output.shape}")
    print(f"Discriminator output shape: {disc_output.shape}")
    print("✓ Models initialized successfully!")
