"""
SAM (Segment Anything Model) module for image segmentation.
"""
import numpy as np
import torch
from segment_anything import sam_model_registry, SamPredictor

class SAMSegmenter:
    """Segment Anything Model for object segmentation."""
    
    def __init__(self, checkpoint_path, model_type="vit_h", device=None):
        """
        Initialize SAM segmenter.
        
        Args:
            checkpoint_path: Path to SAM checkpoint file
            model_type: SAM model type ('vit_h', 'vit_l', 'vit_b')
            device: Device to use ('cuda' or 'cpu'). If None, auto-detects.
        """
        self.device = device if device else (torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'))
        self.model_type = model_type
        
        # Load SAM model
        sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        sam.to(device=self.device)
        
        # Initialize predictor
        self.predictor = SamPredictor(sam)
        print(f"SAM segmenter initialized on {self.device}")
    
    def segment(self, image, bbox, multimask_output=False):
        """
        Segment an object in an image using a bounding box.
        
        Args:
            image: Input image as numpy array (RGB format)
            bbox: Bounding box in format [x1, y1, x2, y2]
            multimask_output: Whether to return multiple masks
        
        Returns:
            masks: Segmentation masks (numpy array)
            scores: Confidence scores for each mask
            logits: Raw logits from the model
        """
        # Set image for prediction
        self.predictor.set_image(image)
        
        # Predict mask
        masks, scores, logits = self.predictor.predict(
            box=bbox,
            multimask_output=multimask_output
        )
        
        return masks, scores, logits
    
    def get_best_mask(self, masks, scores):
        """
        Get the mask with the highest score.
        
        Args:
            masks: Array of masks
            scores: Array of scores
        
        Returns:
            best_mask: The mask with highest score (boolean array)
        """
        if len(scores) > 0:
            best_idx = np.argmax(scores)
            return masks[best_idx]
        return masks[0] if len(masks) > 0 else None

