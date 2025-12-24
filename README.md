# Traffic Vehicle Detection using YOLO

## Computer Vision Project (CSE351)

### Project Overview

This project implements a traffic vehicle detection system using YOLO (You Only Look Once) object detection algorithm. The system can detect and classify various types of vehicles in traffic scenes, which is crucial for traffic monitoring, smart city applications, and road safety systems.

### Project Structure

```
traffic-vehicle-detection/
├── README.md                 # Project overview and instructions
├── requirements.txt          # Python dependencies
├── config.yaml              # YOLO configuration file
├── data/                    # Dataset directory
│   ├── images/              # Training and validation images
│   └── labels/              # YOLO format annotations
├── models/                  # Saved model checkpoints
├── results/                 # Output results and visualizations
│   ├── detections/         # Detection outputs
│   └── metrics/            # Evaluation metrics
├── src/                     # Source code
│   ├── train.py            # Training script
│   ├── evaluate.py         # Evaluation script
│   ├── detect.py           # Inference script
│   └── utils.py            # Utility functions
├── report/                  # Project documentation
│   ├── PROJECT_REPORT.md   # Complete project report
│   ├── PRESENTATION.md     # Presentation outline
│   └── QnA.md              # Q&A for oral defense
└── notebooks/              # Jupyter notebooks (optional)
```

### Quick Start

#### Option 1: Quick Demo (No Dataset Required)

Test the project immediately with pre-trained weights:

```bash
# Check setup
python setup_check.py

# Run demo on an image
python demo.py path/to/your/image.jpg
```

**Windows users**: You can also use `run_setup_check.bat` and `run_demo.bat`

#### Option 2: Full Training (Requires Dataset)

1. **Install Dependencies**

   ```bash
   pip install -r requirements.txt
   ```

2. **Verify Setup**

   ```bash
   python setup_check.py
   ```

3. **Download Dataset**

   - Download from: https://www.kaggle.com/datasets/saumyapatel/traffic-vehicles-object-detection
   - Extract to `data/` directory with structure:
     ```
     data/
     ├── images/
     │   ├── train/
     │   └── val/
     └── labels/
         ├── train/
         └── val/
     ```
   - See `DATASET_SETUP.md` for detailed instructions

4. **Train the Model**

   ```bash
   python src/train.py
   ```

5. **Evaluate the Model**

   ```bash
   python src/evaluate.py
   ```

6. **Run Detection on Images**
   ```bash
   python src/detect.py --source path/to/image.jpg
   ```

**For detailed instructions, see `RUN_PROJECT.md`**

### Dataset Information

- **Source**: Traffic Vehicles Object Detection Dataset (Kaggle)
- **Format**: YOLO format annotations
- **Classes**: Multiple vehicle types (car, bus, truck, motorcycle, etc.)
- **Annotation Format**: Normalized bounding boxes (x_center, y_center, width, height)

### Key Features

- YOLOv8 implementation for real-time object detection
- Comprehensive evaluation metrics (mAP, Precision, Recall)
- Visual detection results with bounding boxes
- Academic-grade documentation and report

### Course Concepts Covered

- Image representation and preprocessing
- Convolutional Neural Networks (CNNs)
- Object detection architectures
- Feature extraction and representation
- Bounding box regression
- Loss functions (classification + localization)
- Evaluation metrics (mAP, IoU, Precision, Recall)

### Author

University Student - CSE351 Computer Vision Course

### License

Academic Use Only
