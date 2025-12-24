# How to Run the Project

## Quick Start Options

### Option 1: Demo (No Dataset Required)

Run a quick demo using pre-trained YOLOv8 weights:

```bash
# First, check your setup
python setup_check.py

# Run demo on an image
python demo.py path/to/your/image.jpg
```

**Note**: This uses COCO pre-trained weights, not traffic-specific. It will detect vehicles but may not be as accurate as a model trained on the traffic dataset.

---

### Option 2: Full Training (Requires Dataset)

#### Step 1: Verify Setup

```bash
python setup_check.py
```

This will check:
- Python version
- Installed dependencies
- Project structure
- Dataset availability

#### Step 2: Install Dependencies (if needed)

```bash
pip install -r requirements.txt
```

#### Step 3: Setup Dataset

1. Download dataset from: https://www.kaggle.com/datasets/saumyapatel/traffic-vehicles-object-detection
2. Follow instructions in `DATASET_SETUP.md`
3. Organize dataset in `data/` directory

#### Step 4: Train Model

```bash
python src/train.py
```

Training will:
- Download pre-trained YOLOv8 weights (first time)
- Train on your dataset
- Save best model to `models/traffic_vehicle_detection/weights/best.pt`
- Take 2-4 hours on GPU, 10-20 hours on CPU

#### Step 5: Evaluate Model

```bash
python src/evaluate.py --model ./models/traffic_vehicle_detection/weights/best.pt
```

#### Step 6: Run Detection

```bash
# On single image
python src/detect.py --source path/to/image.jpg --model ./models/traffic_vehicle_detection/weights/best.pt

# On directory of images
python src/detect.py --source path/to/images/ --model ./models/traffic_vehicle_detection/weights/best.pt

# On video
python src/detect.py --source path/to/video.mp4 --model ./models/traffic_vehicle_detection/weights/best.pt
```

---

## Troubleshooting

### Python Not Found

**Windows**: 
- Install Python from python.org
- Or use: `python3` or `py` command
- Make sure Python is in PATH

**Check installation**:
```bash
python --version
# or
python3 --version
# or
py --version
```

### Dependencies Not Installed

```bash
pip install -r requirements.txt
```

If `pip` not found, use:
```bash
python -m pip install -r requirements.txt
```

### CUDA/GPU Issues

- **No GPU**: Code will automatically use CPU (slower)
- **CUDA errors**: Check PyTorch installation matches your CUDA version
- **Out of memory**: Reduce batch size in `config.yaml`

### Dataset Issues

- **Structure incorrect**: See `DATASET_SETUP.md`
- **No dataset**: Use demo mode (`demo.py`) instead
- **Missing labels**: Ensure label files match image filenames

---

## Expected Output

### Training Output:
```
Training Configuration:
  Epochs: 100
  Batch Size: 16
  Image Size: 640
  Learning Rate: 0.01

Starting Training...
[Training progress bars and metrics]
Training Completed!
Best model saved at: ./models/traffic_vehicle_detection/weights/best.pt
```

### Evaluation Output:
```
Evaluation Results:
mAP@0.5:     0.7523
mAP@0.5:0.95: 0.5234
Precision:   0.8234
Recall:      0.7845
```

### Detection Output:
```
Processing image: image.jpg
Total Detections: 5
Detections by Class:
  car: 3
  bus: 1
  truck: 1
Results saved to: ./results/detections/
```

---

## Quick Commands Reference

```bash
# Setup check
python setup_check.py

# Demo (no training needed)
python demo.py image.jpg

# Full workflow
python src/train.py                    # Train
python src/evaluate.py                 # Evaluate
python src/detect.py --source img.jpg  # Detect
```

---

## Need Help?

1. Check `QUICKSTART.md` for detailed instructions
2. Read `DATASET_SETUP.md` for dataset preparation
3. Review `README.md` for project overview
4. Check error messages and troubleshooting section above

---

**Ready to run!** Start with `python setup_check.py` to verify your setup.

