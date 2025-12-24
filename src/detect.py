"""
Inference script for Traffic Vehicle Detection
Run detection on images or video
"""

import os
import sys
from pathlib import Path
from ultralytics import YOLO
import torch
import argparse
from utils import load_config, visualize_detections, create_directories


def detect_objects(model_path: str, source: str, conf_threshold: float = 0.25,
                  save_dir: str = './results/detections', config_path: str = "config.yaml"):
    """
    Run object detection on images or video.
    
    Args:
        model_path: Path to trained model weights
        source: Path to image, video, or directory
        conf_threshold: Confidence threshold for detections
        save_dir: Directory to save results
        config_path: Path to configuration file
    """
    print("="*60)
    print("Traffic Vehicle Detection - Inference")
    print("="*60)
    
    # Load configuration
    config = load_config(config_path)
    class_names = [config['names'][i] for i in sorted(config['names'].keys())]
    
    # Check if model exists
    if not Path(model_path).exists():
        print(f"ERROR: Model not found at {model_path}")
        print("Please train the model first using train.py")
        sys.exit(1)
    
    # Check if source exists
    if not Path(source).exists():
        print(f"ERROR: Source not found at {source}")
        sys.exit(1)
    
    # Load model
    print(f"\nLoading model from: {model_path}")
    model = YOLO(model_path)
    
    # Create output directory
    create_directories('.', [save_dir])
    
    print(f"\nSource: {source}")
    print(f"Confidence Threshold: {conf_threshold}")
    print(f"Output Directory: {save_dir}")
    
    # Determine if source is image, video, or directory
    source_path = Path(source)
    
    if source_path.is_file():
        # Single image or video
        if source_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
            print("\nProcessing image...")
            results = model.predict(
                source=str(source_path),
                conf=conf_threshold,
                save=True,
                save_txt=True,
                save_conf=True,
                project=save_dir,
                name='detections',
                exist_ok=True
            )
            
            # Visualize results
            output_path = Path(save_dir) / 'detections' / source_path.name
            visualize_detections(
                str(source_path),
                results,
                class_names,
                save_path=str(output_path),
                conf_threshold=conf_threshold
            )
            
        elif source_path.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']:
            print("\nProcessing video...")
            results = model.predict(
                source=str(source_path),
                conf=conf_threshold,
                save=True,
                project=save_dir,
                name='detections',
                exist_ok=True
            )
            print(f"\nVideo processing complete. Output saved to {save_dir}/detections/")
            
    elif source_path.is_dir():
        # Directory of images
        print("\nProcessing directory of images...")
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = [f for f in source_path.iterdir() 
                      if f.suffix.lower() in image_extensions]
        
        if not image_files:
            print(f"ERROR: No image files found in {source}")
            sys.exit(1)
        
        print(f"Found {len(image_files)} images")
        
        results = model.predict(
            source=str(source_path),
            conf=conf_threshold,
            save=True,
            save_txt=True,
            save_conf=True,
            project=save_dir,
            name='detections',
            exist_ok=True
        )
        
        print(f"\nProcessed {len(image_files)} images. Results saved to {save_dir}/detections/")
    
    else:
        print(f"ERROR: Invalid source: {source}")
        sys.exit(1)
    
    # Print detection summary
    print("\n" + "="*60)
    print("Detection Summary")
    print("="*60)
    
    total_detections = 0
    class_counts = {name: 0 for name in class_names}
    
    for result in results:
        if result.boxes is not None:
            num_detections = len(result.boxes)
            total_detections += num_detections
            
            for box in result.boxes:
                cls = int(box.cls[0].cpu().numpy())
                if cls < len(class_names):
                    class_counts[class_names[cls]] += 1
    
    print(f"Total Detections: {total_detections}")
    print("\nDetections by Class:")
    for class_name, count in class_counts.items():
        if count > 0:
            print(f"  {class_name}: {count}")
    
    print(f"\nResults saved to: {save_dir}/detections/")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run object detection on images or video')
    parser.add_argument('--model', type=str,
                       default='./models/traffic_vehicle_detection/weights/best.pt',
                       help='Path to trained model weights')
    parser.add_argument('--source', type=str, required=True,
                       help='Path to image, video, or directory')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold (default: 0.25)')
    parser.add_argument('--save-dir', type=str, default='./results/detections',
                       help='Directory to save results')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    
    args = parser.parse_args()
    
    # Check if CUDA is available
    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Using CPU")
    
    # Run detection
    detect_objects(args.model, args.source, args.conf, args.save_dir, args.config)

