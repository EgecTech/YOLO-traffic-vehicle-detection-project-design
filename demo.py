"""
Demo script for Traffic Vehicle Detection
This script uses pre-trained YOLOv8 weights to demonstrate detection
without requiring the full dataset setup.
"""

import sys
from pathlib import Path

def check_dependencies():
    """Check if required packages are installed."""
    try:
        import torch
        import ultralytics
        import cv2
        import numpy as np
        print("✓ All dependencies are installed")
        return True
    except ImportError as e:
        print(f"✗ Missing dependency: {e}")
        print("\nPlease install dependencies first:")
        print("  pip install -r requirements.txt")
        return False

def run_demo():
    """Run a simple detection demo."""
    print("="*60)
    print("Traffic Vehicle Detection - Demo")
    print("="*60)
    
    # Check dependencies
    if not check_dependencies():
        return
    
    try:
        from ultralytics import YOLO
        import torch
        
        print("\nLoading pre-trained YOLOv8 model...")
        print("(This will download weights automatically on first run)")
        
        # Load pre-trained YOLOv8 model
        # Using 'nano' version for faster demo
        model = YOLO('yolov8n.pt')
        
        print(f"✓ Model loaded successfully")
        print(f"✓ Using device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
        
        # Check if user provided an image
        if len(sys.argv) > 1:
            image_path = sys.argv[1]
            if not Path(image_path).exists():
                print(f"\n✗ Image not found: {image_path}")
                print("Please provide a valid image path")
                return
        else:
            print("\n" + "="*60)
            print("Usage: python demo.py <path_to_image>")
            print("="*60)
            print("\nExample:")
            print("  python demo.py path/to/your/image.jpg")
            print("\nOr provide an image path as argument:")
            print("  python demo.py --help")
            return
        
        print(f"\nProcessing image: {image_path}")
        print("Running detection...")
        
        # Run detection
        results = model.predict(
            source=image_path,
            conf=0.25,
            save=True,
            save_txt=True,
            project='./results',
            name='demo_detections',
            exist_ok=True
        )
        
        # Filter for vehicle classes (COCO classes: car=2, motorcycle=3, bus=5, truck=7)
        vehicle_classes = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
        
        print("\n" + "="*60)
        print("Detection Results:")
        print("="*60)
        
        total_vehicles = 0
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    cls = int(box.cls[0].cpu().numpy())
                    conf = float(box.conf[0].cpu().numpy())
                    if cls in vehicle_classes:
                        total_vehicles += 1
                        print(f"  {vehicle_classes[cls]}: {conf:.2f} confidence")
        
        if total_vehicles == 0:
            print("  No vehicles detected (or image doesn't contain vehicles)")
            print("  Note: This uses COCO pre-trained weights, not traffic-specific")
        
        print(f"\nTotal vehicles detected: {total_vehicles}")
        print(f"\nResults saved to: ./results/demo_detections/")
        print("="*60)
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure all dependencies are installed: pip install -r requirements.txt")
        print("2. Check that the image path is correct")
        print("3. Ensure you have internet connection (for downloading weights)")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ['--help', '-h']:
        print("="*60)
        print("Traffic Vehicle Detection - Demo Script")
        print("="*60)
        print("\nThis demo uses pre-trained YOLOv8 weights to demonstrate")
        print("object detection without requiring the full dataset setup.")
        print("\nUsage:")
        print("  python demo.py <path_to_image>")
        print("\nExample:")
        print("  python demo.py my_image.jpg")
        print("\nNote:")
        print("  - Uses COCO pre-trained weights (not traffic-specific)")
        print("  - For best results, train on traffic dataset first")
        print("  - See README.md for full training instructions")
    else:
        run_demo()

