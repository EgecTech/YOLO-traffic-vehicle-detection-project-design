"""
Utility functions for Traffic Vehicle Detection Project
"""

import os
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict
import yaml


def load_config(config_path: str = "config.yaml") -> Dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_directories(base_path: str, dirs: List[str]):
    """Create necessary directories if they don't exist."""
    for dir_name in dirs:
        dir_path = Path(base_path) / dir_name
        dir_path.mkdir(parents=True, exist_ok=True)
    print(f"Created directories: {dirs}")


def visualize_detections(image_path: str, detections: List, 
                         class_names: List[str], save_path: str = None,
                         conf_threshold: float = 0.25):
    """
    Visualize detection results on an image.
    
    Args:
        image_path: Path to input image
        detections: List of detection results from YOLO
        class_names: List of class names
        save_path: Path to save visualization
        conf_threshold: Confidence threshold for display
    """
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]
    
    # Color palette for different classes
    colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))
    
    # Draw bounding boxes
    for det in detections:
        if len(det.boxes) > 0:
            boxes = det.boxes
            for box in boxes:
                # Extract box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                cls = int(box.cls[0].cpu().numpy())
                
                if conf < conf_threshold:
                    continue
                
                # Get class name and color
                class_name = class_names[cls] if cls < len(class_names) else f"Class_{cls}"
                color = tuple((colors[cls % len(colors)][:3] * 255).astype(int))
                
                # Draw bounding box
                cv2.rectangle(image_rgb, (int(x1), int(y1)), (int(x2), int(y2)), 
                            color, 2)
                
                # Draw label
                label = f"{class_name} {conf:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 
                                              0.5, 1)
                cv2.rectangle(image_rgb, (int(x1), int(y1) - label_size[1] - 10),
                            (int(x1) + label_size[0], int(y1)), color, -1)
                cv2.putText(image_rgb, label, (int(x1), int(y1) - 5),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Display or save
    plt.figure(figsize=(12, 8))
    plt.imshow(image_rgb)
    plt.axis('off')
    plt.title('Vehicle Detection Results', fontsize=14, fontweight='bold')
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"Visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def calculate_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.
    
    Args:
        box1: [x1, y1, x2, y2] format
        box2: [x1, y1, x2, y2] format
    
    Returns:
        IoU value
    """
    # Calculate intersection area
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])
    
    if x2_inter < x1_inter or y2_inter < y1_inter:
        return 0.0
    
    inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    
    # Calculate union area
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area


def print_metrics(metrics: Dict, title: str = "Evaluation Metrics"):
    """Print evaluation metrics in a formatted way."""
    print("\n" + "="*50)
    print(f"{title}")
    print("="*50)
    
    if 'mAP50' in metrics:
        print(f"mAP@0.5:     {metrics['mAP50']:.4f}")
    if 'mAP50-95' in metrics:
        print(f"mAP@0.5:0.95: {metrics['mAP50-95']:.4f}")
    if 'precision' in metrics:
        print(f"Precision:   {metrics['precision']:.4f}")
    if 'recall' in metrics:
        print(f"Recall:      {metrics['recall']:.4f}")
    
    print("="*50 + "\n")


def check_dataset_structure(data_path: str) -> bool:
    """Check if dataset structure is correct."""
    required_dirs = [
        'images/train',
        'images/val',
        'labels/train',
        'labels/val'
    ]
    
    for dir_name in required_dirs:
        dir_path = Path(data_path) / dir_name
        if not dir_path.exists():
            print(f"Warning: {dir_path} does not exist!")
            return False
    
    print("Dataset structure is correct!")
    return True

