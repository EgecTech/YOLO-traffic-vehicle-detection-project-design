"""
Evaluation script for Traffic Vehicle Detection model
Computes metrics: mAP, Precision, Recall
"""

import os
import sys
from pathlib import Path
from ultralytics import YOLO
import torch
from utils import load_config, print_metrics
import json


def evaluate_model(model_path: str, config_path: str = "config.yaml", 
                   split: str = 'val'):
    """
    Evaluate trained YOLO model on validation/test set.
    
    Args:
        model_path: Path to trained model weights
        config_path: Path to configuration file
        split: Dataset split to evaluate on ('val' or 'test')
    """
    print("="*60)
    print("Traffic Vehicle Detection - Model Evaluation")
    print("="*60)
    
    # Load configuration
    config = load_config(config_path)
    
    # Check if model exists
    if not Path(model_path).exists():
        print(f"ERROR: Model not found at {model_path}")
        print("Please train the model first using train.py")
        sys.exit(1)
    
    # Load model
    print(f"\nLoading model from: {model_path}")
    model = YOLO(model_path)
    
    # Get dataset path
    data_path = config.get('path', './data')
    dataset_config = Path(config_path)
    
    print(f"\nEvaluating on: {split} set")
    print(f"Dataset: {data_path}")
    
    # Run validation
    print("\n" + "="*60)
    print("Running Evaluation...")
    print("="*60 + "\n")
    
    results = model.val(
        data=str(dataset_config.absolute()),
        split=split,
        imgsz=640,
        conf=0.25,
        iou=0.45,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        plots=True,
        save_json=True,
        save_hybrid=False,
        verbose=True
    )
    
    # Extract metrics
    metrics = {
        'mAP50': results.box.map50,
        'mAP50-95': results.box.map,
        'precision': results.box.mp,
        'recall': results.box.mr,
    }
    
    # Print metrics
    print_metrics(metrics, "Evaluation Results")
    
    # Print per-class metrics if available
    if hasattr(results.box, 'maps'):
        print("\nPer-Class mAP@0.5:")
        class_names = config.get('names', {})
        for i, map_val in enumerate(results.box.maps):
            class_name = class_names.get(i, f"Class_{i}")
            print(f"  {class_name}: {map_val:.4f}")
    
    # Save metrics to file
    metrics_path = Path('./results/metrics/evaluation_metrics.json')
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    
    print(f"\nMetrics saved to: {metrics_path}")
    
    # Print confusion matrix location
    results_dir = Path(model_path).parent.parent
    confusion_matrix_path = results_dir / 'confusion_matrix.png'
    if confusion_matrix_path.exists():
        print(f"Confusion matrix saved to: {confusion_matrix_path}")
    
    return metrics, results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate YOLO model for traffic vehicle detection')
    parser.add_argument('--model', type=str, 
                       default='./models/traffic_vehicle_detection/weights/best.pt',
                       help='Path to trained model weights')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--split', type=str, default='val',
                       choices=['val', 'test'],
                       help='Dataset split to evaluate on')
    
    args = parser.parse_args()
    
    # Check if CUDA is available
    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Using CPU")
    
    # Evaluate model
    evaluate_model(args.model, args.config, args.split)

