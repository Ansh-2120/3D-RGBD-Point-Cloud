"""
Depth Anything V2 depth estimation module.
"""
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from pathlib import Path
import sys

# Add Depth-Anything-V2 to path
sys.path.insert(0, str(Path(__file__).parent / "Depth-Anything-V2" / "metric_depth"))
from depth_anything_v2.dpt import DepthAnythingV2

class DepthEstimator:
    """Depth Anything V2 for metric depth estimation."""
    
    def __init__(self, checkpoint_path, encoder='vitl', max_depth=20.0, device=None):
        """
        Initialize Depth Anything V2 model.
        
        Args:
            checkpoint_path: Path to model checkpoint (.pth file)
            encoder: Model encoder ('vits', 'vitb', 'vitl', 'vitg')
            max_depth: Maximum depth value in meters
            device: Device to use ('cuda' or 'cpu'). If None, auto-detects.
        """
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.encoder = encoder
        self.max_depth = max_depth
        
        # Model configurations
        model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
            'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
        }
        
        if encoder not in model_configs:
            raise ValueError(f"Unknown encoder: {encoder}. Choose from {list(model_configs.keys())}")
        
        # Initialize model
        self.model = DepthAnythingV2(**{**model_configs[encoder], 'max_depth': max_depth})
        
        # Load checkpoint
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
                elif 'state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['state_dict'], strict=False)
                else:
                    self.model.load_state_dict(checkpoint, strict=False)
            else:
                self.model.load_state_dict(checkpoint, strict=False)
        except Exception as e:
            print(f"Warning: Error loading checkpoint: {e}")
            print("Attempting to load with strict=False...")
            try:
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                self.model.load_state_dict(checkpoint, strict=False)
            except Exception as e2:
                raise RuntimeError(f"Failed to load checkpoint: {e2}")
        
        self.model = self.model.to(self.device).eval()
        print(f"Depth Anything V2 ({encoder}) initialized on {self.device}")
    
    def estimate_depth(self, image, input_size=518):
        """
        Estimate depth for an image.
        
        Args:
            image: Input image (PIL Image, numpy array, or OpenCV BGR image)
            input_size: Input size for the model (default: 518)
        
        Returns:
            depth: Depth map in meters (numpy array)
        """
        # Convert PIL Image to numpy array if needed
        if hasattr(image, 'size'):
            # PIL Image
            image_np = np.array(image)
            if len(image_np.shape) == 3 and image_np.shape[2] == 3:
                # RGB to BGR for OpenCV
                image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        else:
            # Assume numpy array
            image_np = image.copy()
            if len(image_np.shape) == 3 and image_np.shape[2] == 3:
                # Already in BGR format (OpenCV default)
                pass
        
        # Patch image2tensor to use our device
        original_image2tensor = self.model.image2tensor
        device = self.device  # Capture device for closure
        
        def patched_image2tensor(raw_image, input_size):
            from torchvision.transforms import Compose
            from depth_anything_v2.util.transform import Resize, NormalizeImage, PrepareForNet
            
            transform = Compose([
                Resize(
                    width=input_size,
                    height=input_size,
                    resize_target=False,
                    keep_aspect_ratio=True,
                    ensure_multiple_of=14,
                    resize_method='lower_bound',
                    image_interpolation_method=cv2.INTER_CUBIC,
                ),
                NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                PrepareForNet(),
            ])
            
            h, w = raw_image.shape[:2]
            image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB) / 255.0
            image = transform({'image': image})['image']
            image = torch.from_numpy(image).unsqueeze(0).to(device)
            
            return image, (h, w)
        
        # Temporarily replace image2tensor
        self.model.image2tensor = patched_image2tensor
        
        try:
            # Use the model's infer_image method
            depth = self.model.infer_image(image_np, input_size)
        finally:
            # Restore original method
            self.model.image2tensor = original_image2tensor
        
        return depth
    
    def estimate_depth_tensor(self, image_tensor):
        """
        Estimate depth from a preprocessed tensor.
        
        Args:
            image_tensor: Preprocessed image tensor (B, C, H, W)
        
        Returns:
            depth: Depth map in meters (numpy array)
        """
        with torch.no_grad():
            pred = self.model(image_tensor)
            
            # Handle different output formats
            if isinstance(pred, dict):
                pred = pred.get('metric_depth', pred.get('out'))
            elif isinstance(pred, (list, tuple)):
                pred = pred[-1]
            
            # Convert to numpy
            depth = pred.squeeze().detach().cpu().numpy()
        
        return depth

