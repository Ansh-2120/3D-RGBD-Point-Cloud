"""
YOLO World detector module for object detection using text prompts.
"""
import numpy as np
import torch
from inference.models import YOLOWorld
import supervision as sv


class YOLODetector:
    """YOLO World detector for zero-shot object detection."""
    
    def __init__(self, model_id="yolo_world/x", device=None):
        """
        Initialize YOLO World detector.
        
        Args:
            model_id: Model ID for YOLO World (default: "yolo_world/x")
            device: Device to use ('cuda' or 'cpu'). If None, auto-detects.
        """
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.yolo_world = YOLOWorld(model_id=model_id)
        self.yolo_world.model.to(self.device)
        print(f"YOLO World detector initialized on {self.device}")
    
    def detect(self, image, prompt, confidence_threshold=0.5, nms_threshold=0.5):
        """
        Detect objects in an image using a text prompt.
        
        Args:
            image: Input image (numpy array or PIL Image)
            prompt: Text prompt describing the object to detect
            confidence_threshold: Confidence threshold for detections
            nms_threshold: Non-maximum suppression threshold
        
        Returns:
            detections: Supervision Detections object with bounding boxes
        """
        # Set the class to detect
        self.yolo_world.set_classes([prompt])
        
        # Run inference
        results = self.yolo_world.infer(image, confidence=confidence_threshold)
        detections = sv.Detections.from_inference(results).with_nms(
            class_agnostic=True, 
            threshold=nms_threshold
        )
        
        return detections
    
    def select_best_detection(self, detections):
        """
        Select the detection with the highest confidence.
        
        Args:
            detections: Supervision Detections object
        
        Returns:
            detections: Detections object with only the best detection
        """
        if len(detections.xyxy) > 0:
            max_conf_idx = np.argmax(detections.confidence)
            detections.xyxy = [detections.xyxy[max_conf_idx]]
            detections.class_id = [detections.class_id[max_conf_idx]]
            detections.confidence = [detections.confidence[max_conf_idx]]
            if hasattr(detections, 'data'):
                detections.data['class_name'] = detections.data.get('class_name', ['object'])[max_conf_idx]
        
        return detections

