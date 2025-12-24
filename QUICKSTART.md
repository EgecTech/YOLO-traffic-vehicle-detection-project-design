# Quick Start Guide
## Traffic Vehicle Detection using YOLO

This guide will help you get started quickly with the project.

---

## Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended) or CPU
- 8GB+ RAM
- 10GB+ free disk space

---

## Installation

### 1. Clone or Download Project

```bash
cd traffic-vehicle-detection
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: If you have CUDA, PyTorch will automatically use GPU. Otherwise, it will use CPU.

---

## Dataset Setup

### Option 1: Using Provided Dataset

1. Download dataset from: https://www.kaggle.com/datasets/saumyapatel/traffic-vehicles-object-detection
2. Extract and organize according to `DATASET_SETUP.md`
3. Place in `data/` directory

### Option 2: Using Pre-trained Model (Skip Training)

If you just want to test detection without training:
- YOLOv8 comes with pre-trained weights
- You can run inference directly (though it won't be specific to traffic vehicles)

---

## Quick Test (Without Training)

Test with a pre-trained model on a sample image:

```bash
# Using YOLOv8 pre-trained on COCO
python src/detect.py --source path/to/your/image.jpg --model yolov8n.pt
```

**Note**: This uses COCO pre-trained weights, not traffic-specific. For best results, train on the traffic dataset first.

---

## Full Workflow

### Step 1: Prepare Dataset

Follow instructions in `DATASET_SETUP.md` to organize your dataset.

### Step 2: Train Model

```bash
python src/train.py
```

**Training Time**:
- GPU: ~2-4 hours for 100 epochs
- CPU: ~10-20 hours (not recommended)

**Monitor Training**:
- Check `models/traffic_vehicle_detection/` for training logs
- View training curves and metrics

### Step 3: Evaluate Model

```bash
python src/evaluate.py --model ./models/traffic_vehicle_detection/weights/best.pt
```

This will:
- Run evaluation on validation set
- Compute mAP, Precision, Recall
- Generate confusion matrix
- Save metrics to `results/metrics/`

### Step 4: Run Detection

**On Single Image**:
```bash
python src/detect.py --source path/to/image.jpg --model ./models/traffic_vehicle_detection/weights/best.pt
```

**On Directory of Images**:
```bash
python src/detect.py --source path/to/images/ --model ./models/traffic_vehicle_detection/weights/best.pt
```

**On Video**:
```bash
python src/detect.py --source path/to/video.mp4 --model ./models/traffic_vehicle_detection/weights/best.pt
```

---

## Configuration

Edit `config.yaml` to customize:

- **Model size**: Change `model: yolov8n.pt` to `yolov8s.pt`, `yolov8m.pt`, etc.
  - `n` = nano (fastest, smallest)
  - `s` = small
  - `m` = medium
  - `l` = large
  - `x` = xlarge (slowest, most accurate)

- **Training parameters**: Adjust epochs, batch size, learning rate

- **Classes**: Update if your dataset has different classes

---

## Troubleshooting

### "CUDA out of memory"
- Reduce batch size in `config.yaml` (try 8 or 4)
- Use smaller model (yolov8n instead of yolov8m)

### "Dataset structure is incorrect"
- Check `DATASET_SETUP.md`
- Verify all directories exist
- Ensure labels match image filenames

### "Model not found"
- Make sure you've trained the model first
- Check path in command matches saved model location

### Slow Training/Inference
- Use GPU if available
- Reduce image size in config (try 416 instead of 640)
- Use smaller model variant

---

## Expected Results

After training, you should see:
- **mAP@0.5**: 0.75-0.85
- **Precision**: 0.80-0.90
- **Recall**: 0.75-0.85

Results depend on:
- Dataset quality and size
- Training duration
- Model variant used

---

## Next Steps

1. **Read the Report**: See `report/PROJECT_REPORT.md` for detailed explanation
2. **Prepare Presentation**: Use `report/PRESENTATION.md` as outline
3. **Review Q&A**: Study `report/QnA.md` for oral defense preparation
4. **Experiment**: Try different hyperparameters, model sizes, augmentations

---

## Getting Help

- Check documentation in `report/` folder
- Review code comments in `src/` files
- Refer to Ultralytics YOLO docs: https://docs.ultralytics.com

---

**Good luck with your project!**

