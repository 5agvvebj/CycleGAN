"""
CycleGAN Evaluation Metrics:
1. Fréchet Inception Distance (FID)
2. Inception Score (IS)
3. Cycle Consistency Error
4. Perceptual Loss (LPIPS)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import inception_v3
import numpy as np
from scipy import stats


# ==================== INCEPTION NETWORK SETUP ====================
def get_inception_model(device='cpu'):
    """
    Load pre-trained Inception-v3 model for feature extraction
    
    Returns:
        Model that outputs 2048-dim feature vectors
    """
    inception = inception_v3(pretrained=True, transform_input=False).to(device)
    inception.eval()
    
    # Remove classification layer, use features only
    # inception.fc = Identity()  # Keep this if you want, or just use conv features
    
    return inception


# ==================== FRÉCHET INCEPTION DISTANCE (FID) ====================
def compute_fid(real_images, generated_images, inception_model, device='cpu'):
    """
    Compute Fréchet Inception Distance (FID)
    
    Measures similarity between distributions of real and generated images.
    Uses feature distributions from pre-trained Inception-v3 network.
    
    Formula:
    FID = ||μ_real - μ_gen||² + Tr(Σ_real + Σ_gen - 2√(Σ_real Σ_gen))
    
    Where:
    - μ: mean of features
    - Σ: covariance of features
    - Tr: trace of matrix
    
    Args:
        real_images: Tensor (N, 3, H, W) normalized to [0, 1]
        generated_images: Tensor (N, 3, H, W) normalized to [0, 1]
        inception_model: Pre-trained Inception-v3
        device: 'cuda' or 'cpu'
    
    Returns:
        FID score (float)
        - FID < 10: Exceptional quality
        - FID 10-30: High quality
        - FID 30-50: Reasonable quality
        - FID > 100: Poor quality
    """
    inception_model.eval()
    
    with torch.no_grad():
        # Get features for real images
        real_features = []
        for i in range(0, len(real_images), 32):  # Process in batches
            batch = real_images[i:i+32].to(device)
            features = inception_model(batch)
            real_features.append(features.cpu().numpy())
        real_features = np.concatenate(real_features, axis=0)
        
        # Get features for generated images
        gen_features = []
        for i in range(0, len(generated_images), 32):
            batch = generated_images[i:i+32].to(device)
            features = inception_model(batch)
            gen_features.append(features.cpu().numpy())
        gen_features = np.concatenate(gen_features, axis=0)
    
    # Compute mean and covariance
    mu_real = real_features.mean(axis=0)
    sigma_real = np.cov(real_features.T)
    
    mu_gen = gen_features.mean(axis=0)
    sigma_gen = np.cov(gen_features.T)
    
    # Compute Fréchet distance
    diff = mu_real - mu_gen
    
    # Compute matrix square root
    covmean = stats.sqrtm(sigma_real @ sigma_gen).real
    
    # FID score
    fid = np.sqrt(np.sum(diff ** 2) + np.trace(sigma_real + sigma_gen - 2 * covmean))
    
    return float(fid)


# ==================== INCEPTION SCORE (IS) ====================
def compute_inception_score(generated_images, inception_model, device='cpu', splits=10):
    """
    Compute Inception Score (IS)
    
    Measures quality and diversity of generated images:
    - Quality: How close to real images (p(y|x))
    - Diversity: Spread across different classes (p(y))
    
    Formula:
    IS = exp(E_x[KL(p(y|x) || p(y))])
    
    Where p(y|x) is confidence for class y given image x
    
    Args:
        generated_images: Tensor (N, 3, H, W) normalized to [0, 1]
        inception_model: Pre-trained Inception-v3
        device: 'cuda' or 'cpu'
        splits: Number of splits for computing mean/std
    
    Returns:
        Tuple (mean_is, std_is)
        - IS > 8: Excellent quality
        - IS 5-8: Good quality
        - IS < 5: Poor quality
    """
    inception_model.eval()
    
    scores = []
    n_samples = len(generated_images)
    split_size = n_samples // splits
    
    with torch.no_grad():
        for i in range(splits):
            start_idx = i * split_size
            end_idx = (i + 1) * split_size if i < splits - 1 else n_samples
            
            batch = generated_images[start_idx:end_idx].to(device)
            
            # Get logits (before softmax)
            logits = inception_model(batch)
            p_y_x = F.softmax(logits, dim=1)  # Confidence for each class
            
            # p(y) = mean confidence across batch
            p_y = p_y_x.mean(dim=0)
            
            # KL divergence: D_KL(p(y|x) || p(y))
            # = sum_y p(y|x) * log(p(y|x) / p(y))
            kl_divergence = (p_y_x * (torch.log(p_y_x) - torch.log(p_y))).sum(dim=1)
            
            # IS = exp(E[KL])
            is_score = torch.exp(kl_divergence.mean()).item()
            scores.append(is_score)
    
    return np.mean(scores), np.std(scores)


# ==================== CYCLE CONSISTENCY ERROR ====================
def compute_cycle_error(real_a, fake_b, recovered_a, 
                        real_b, fake_a, recovered_b):
    """
    Compute cycle consistency reconstruction error
    
    L_cycle = ||A→B→A - A||_1 + ||B→A→B - B||_1
    
    Args:
        real_a, real_b: Original images
        fake_b, fake_a: Translated images
        recovered_a, recovered_b: Cycle reconstructions
    
    Returns:
        Dict with cycle errors
    """
    criterion = nn.L1Loss()
    
    cycle_error_a = criterion(recovered_a, real_a).item()
    cycle_error_b = criterion(recovered_b, real_b).item()
    
    return {
        'cycle_error_a': cycle_error_a,
        'cycle_error_b': cycle_error_b,
        'cycle_error_avg': (cycle_error_a + cycle_error_b) / 2
    }


# ==================== PERCEPTUAL LOSS (LPIPS) ====================
class PerceptualLoss(nn.Module):
    """
    Perceptual Loss using VGG19 features
    
    Measures human perceptual similarity between images
    Uses intermediate features from VGG19 instead of pixel differences
    """
    
    def __init__(self, device='cpu'):
        super().__init__()
        
        # Load VGG19
        vgg = inception_v3(pretrained=True).to(device)
        # Use intermediate features
        self.features = vgg.aux_logits
        
        self.device = device
        
        # Normalize with ImageNet stats
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    
    def forward(self, x, y):
        """
        Compute perceptual loss between x and y
        
        Args:
            x, y: Images normalized to [-1, 1]
        
        Returns:
            Perceptual loss (scalar)
        """
        # Normalize images
        x = (x + 1) / 2  # [-1, 1] → [0, 1]
        y = (y + 1) / 2
        
        x = (x - self.mean) / self.std
        y = (y - self.mean) / self.std
        
        # Extract features
        x_features = self.features(x)
        y_features = self.features(y)
        
        # L1 loss on features
        loss = F.l1_loss(x_features, y_features)
        
        return loss


# ==================== SSIM (Structural Similarity) ====================
def compute_ssim(img1, img2):
    """
    Compute Structural Similarity Index (SSIM)
    
    Measures structural similarity (0 = different, 1 = identical)
    
    Args:
        img1, img2: Images (B, 3, H, W) in [0, 1]
    
    Returns:
        SSIM score (float)
    """
    # Convert to grayscale
    if img1.shape[1] == 3:
        img1 = 0.299 * img1[:, 0] + 0.587 * img1[:, 1] + 0.114 * img1[:, 2]
        img2 = 0.299 * img2[:, 0] + 0.587 * img2[:, 1] + 0.114 * img2[:, 2]
    
    # Simple SSIM computation (simplified version)
    # Full SSIM would use Gaussian kernels
    
    mean1 = img1.mean()
    mean2 = img2.mean()
    
    var1 = ((img1 - mean1) ** 2).mean()
    var2 = ((img2 - mean2) ** 2).mean()
    
    covar = ((img1 - mean1) * (img2 - mean2)).mean()
    
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    
    ssim = ((2 * mean1 * mean2 + c1) * (2 * covar + c2)) / \
           ((mean1 ** 2 + mean2 ** 2 + c1) * (var1 + var2 + c2))
    
    return float(ssim.item()) if isinstance(ssim, torch.Tensor) else float(ssim)


# ==================== METRICS SUMMARY ====================
class EvaluationMetrics:
    """Unified metrics computation"""
    
    def __init__(self, device='cpu'):
        self.device = device
        self.inception_model = get_inception_model(device)
    
    def evaluate_batch(self, real_images, generated_images):
        """
        Compute all metrics for a batch
        
        Args:
            real_images: (N, 3, H, W) in [0, 1]
            generated_images: (N, 3, H, W) in [0, 1]
        
        Returns:
            Dict with all metric values
        """
        metrics = {}
        
        # FID
        metrics['fid'] = compute_fid(real_images, generated_images, 
                                     self.inception_model, self.device)
        
        # IS
        is_mean, is_std = compute_inception_score(generated_images,
                                                   self.inception_model, 
                                                   self.device)
        metrics['is_mean'] = is_mean
        metrics['is_std'] = is_std
        
        # SSIM
        metrics['ssim'] = compute_ssim(real_images, generated_images)
        
        return metrics


if __name__ == "__main__":
    print("Testing evaluation metrics...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create dummy data (denormalized)
    real_imgs = (torch.randn(10, 3, 256, 256) + 1) / 2  # [0, 1]
    gen_imgs = (torch.randn(10, 3, 256, 256) + 1) / 2   # [0, 1]
    
    # Load metrics
    metrics = EvaluationMetrics(device=device)
    
    print("\nComputing metrics (this takes a moment)...")
    results = metrics.evaluate_batch(real_imgs, gen_imgs)
    
    print(f"\n✓ FID: {results['fid']:.2f}")
    print(f"✓ IS: {results['is_mean']:.2f} ± {results['is_std']:.2f}")
    print(f"✓ SSIM: {results['ssim']:.4f}")
    print("\n✓ Evaluation metrics initialized successfully!")
