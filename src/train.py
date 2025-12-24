"""
Training script for Traffic Vehicle Detection using YOLO
"""

import os
import sys
from pathlib import Path
from ultralytics import YOLO
import torch
from utils import load_config, create_directories, check_dataset_structure


def train_model(config_path: str = "config.yaml"):
    """
    Train YOLO model on traffic vehicle detection dataset.
    
    Args:
        config_path: Path to configuration file
    """
    print("="*60)
    print("Traffic Vehicle Detection - YOLO Training")
    print("="*60)
    
    # Load configuration
    config = load_config(config_path)
    
    # Check dataset structure
    data_path = config.get('path', './data')
    if not check_dataset_structure(data_path):
        print("ERROR: Dataset structure is incorrect. Please check your dataset.")
        sys.exit(1)
    
    # Create necessary directories
    create_directories('.', ['models', 'results', 'results/detections', 'results/metrics'])
    
    # Initialize YOLO model
    model_name = config.get('model', 'yolov8n.pt')
    print(f"\nInitializing model: {model_name}")
    model = YOLO(model_name)
    
    # Training parameters
    epochs = config.get('epochs', 100)
    batch_size = config.get('batch_size', 16)
    img_size = config.get('img_size', 640)
    learning_rate = config.get('learning_rate', 0.01)
    
    print(f"\nTraining Configuration:")
    print(f"  Epochs: {epochs}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Image Size: {img_size}")
    print(f"  Learning Rate: {learning_rate}")
    print(f"  Dataset Path: {data_path}")
    
    # Prepare dataset config path
    dataset_config = Path(config_path)
    
    # Train the model
    print("\n" + "="*60)
    print("Starting Training...")
    print("="*60 + "\n")
    
    results = model.train(
        data=str(dataset_config.absolute()),
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        lr0=learning_rate,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        project='./models',
        name='traffic_vehicle_detection',
        exist_ok=True,
        pretrained=True,
        optimizer='SGD',
        verbose=True,
        save=True,
        save_period=10,  # Save checkpoint every 10 epochs
        val=True,
        plots=True,
        augment=config.get('augment', True)
    )
    
    print("\n" + "="*60)
    print("Training Completed!")
    print("="*60)
    
    # Save best model path
    best_model_path = Path('./models/traffic_vehicle_detection/weights/best.pt')
    if best_model_path.exists():
        print(f"\nBest model saved at: {best_model_path}")
        print(f"You can use this model for evaluation and inference.")
    else:
        print("\nWarning: Best model not found. Check training logs.")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train YOLO model for traffic vehicle detection')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    
    args = parser.parse_args()
    
    # Check if CUDA is available
    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Using CPU (training will be slower)")
    
    # Train model
    train_model(args.config)

