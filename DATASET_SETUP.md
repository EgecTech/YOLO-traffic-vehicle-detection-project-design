# Dataset Setup Guide
## Traffic Vehicles Object Detection Dataset

### Step 1: Download Dataset

1. Go to: https://www.kaggle.com/datasets/saumyapatel/traffic-vehicles-object-detection
2. Download the dataset (you may need a Kaggle account)
3. Extract the downloaded zip file

### Step 2: Organize Dataset Structure

Your dataset should be organized in the following structure:

```
data/
├── images/
│   ├── train/          # Training images
│   └── val/            # Validation images
└── labels/
    ├── train/          # Training annotations (YOLO format)
    └── val/            # Validation annotations (YOLO format)
```

### Step 3: Verify Dataset Format

**Image Files**: 
- Common formats: `.jpg`, `.png`, `.jpeg`
- Recommended size: 640×640 or larger (YOLO will resize)

**Label Files**:
- One `.txt` file per image
- Same filename as image (e.g., `image001.jpg` → `image001.txt`)
- Format: `class_id x_center y_center width height` (all normalized 0-1)
- One object per line

**Example Label File** (`image001.txt`):
```
0 0.5 0.5 0.3 0.4
1 0.2 0.3 0.15 0.2
```

This means:
- A car (class 0) at center (0.5, 0.5) with size (0.3, 0.4)
- A bus (class 1) at center (0.2, 0.3) with size (0.15, 0.2)

### Step 4: Update Configuration

Edit `config.yaml` to match your dataset:

1. **Update class names** if different:
   ```yaml
   names:
     0: car
     1: bus
     2: truck
     3: motorcycle
     4: bicycle
   ```

2. **Update number of classes** (`nc`) if different:
   ```yaml
   nc: 5  # Number of classes
   ```

3. **Verify paths**:
   ```yaml
   path: ./data
   train: images/train
   val: images/val
   ```

### Step 5: Verify Dataset

Run this Python script to verify your dataset:

```python
from pathlib import Path
from utils import check_dataset_structure

# Check structure
if check_dataset_structure('./data'):
    print("Dataset structure is correct!")
else:
    print("Please fix the dataset structure.")
```

### Common Issues

**Issue**: "Dataset structure is incorrect"
- **Solution**: Make sure all directories exist and follow the exact structure above

**Issue**: "No images found"
- **Solution**: Check that image files are in `data/images/train/` and `data/images/val/`

**Issue**: "Label files not found"
- **Solution**: Ensure label files have same names as images (with `.txt` extension)

**Issue**: "Invalid annotation format"
- **Solution**: Check that label files contain normalized coordinates (0-1 range)

### Dataset Statistics

After setup, you can check dataset statistics:

- Number of training images
- Number of validation images
- Class distribution
- Average objects per image

This helps understand your dataset before training.

### Next Steps

Once dataset is set up:
1. Run `python src/train.py` to start training
2. Monitor training progress
3. Evaluate with `python src/evaluate.py`
4. Test detection with `python src/detect.py --source path/to/image.jpg`

---

**Note**: If your dataset has a different structure, you may need to reorganize it or modify the configuration file accordingly.

