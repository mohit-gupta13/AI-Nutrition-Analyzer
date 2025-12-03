# 🥗 AI Nutrition Analyzer - Fruits & Vegetables

An advanced Streamlit application powered by a custom-trained YOLOv8n model for comprehensive fruit and vegetable detection with nutritional analysis, health insights, and detailed training visualizations.

**🎓 Model trained on Google Colab** | **📊 7,044 images** | **🍎 32 classes** | **⚡ GPU-accelerated**

## ✨ Features

### 🔍 Smart Detection
- Custom-trained YOLOv8 model specialized for fruits and vegetables
- Real-time object detection with confidence scores
- Support for **32 different fruits and vegetables**
- Visual bounding boxes with calorie annotations on detected items

### 📊 Comprehensive Analytics
- **Interactive Dashboards**: Three-tab interface for different levels of analysis
- **Calorie Distribution**: Pie chart showing breakdown by food item
- **Macronutrient Analysis**: Protein, carbs, and fat visualization
- **Item Comparison**: Bar charts for easy calorie comparison
- **Health Score**: AI-calculated score based on nutritional quality

### 🎯 Detailed Insights
- Complete nutritional breakdown (calories, protein, carbs, fat, fiber)
- Detection confidence levels for each item
- Food categorization with visual indicators
- Macro pie charts for individual items
- Daily calorie goal tracking
- Personalized health recommendations

### 📈 Nutrition Tracking
- Customizable daily calorie goals
- Progress bars for macro targets
- Daily calorie percentage calculations
- Average detection confidence metrics

### 🎯 Model Training Analytics
- **Training Overview Dashboard**: 5-metric summary with Total Epochs, Best mAP@50, Final Precision, Recall, and mAP@50-95
- **Model Evaluation Curves**: F1-Confidence, Precision-Recall, Precision-Confidence, and Recall-Confidence curves
- **Confusion Matrix & Results**: Normalized confusion matrix and training results overview
- **Data Distribution**: Dataset label distribution visualization
- **Training Samples**: Visual inspection of training batches with annotations
- **Validation Predictions**: Side-by-side comparison of ground truth vs model predictions

## 🍎 Supported Food Items (32 Classes)

### Fruits (17):
- Apple, Avocado, Banana, Cherry, Dragon Fruit, Guava, Kiwi, Mango
- Orange, Oren, Peach, Pear, Pineapple, Strawberry, Sugar Apple, Watermelon, Egg

### Vegetables (15):
- Bitter Melon, Brinjal (Eggplant), Cabbage, Calabash, Capsicum
- Cauliflower, Cucumber, Garlic, Ginger, Green Chili
- Lady Finger (Okra), Onion, Potato, Sponge Gourd, Tomato

## 📊 Dataset Source

This application uses the **Fruits and Vegetables Detection Dataset** from Roboflow Universe:

- **Source**: [Roboflow Universe - Calories Workspace](https://universe.roboflow.com/calories/fruits-and-veg-2-x027v/dataset/2)
- **Project**: fruits-and-veg-2-x027v
- **Version**: 2
- **License**: CC BY 4.0 (Commercial use allowed)
- **Export Date**: Nov 4, 2025
- **Total Images**: 7,044 images
  - Training: 5,555 images
  - Validation: 536 images
  - Test: 953 images
- **Format**: YOLOv8 (normalized YOLO format)
- **Image Size**: 640x640 pixels

The dataset is included in this repository under `dataset_fruits_vegies/` with full annotations and configuration files.

## 🎓 Model Training

The YOLOv8n model was trained from scratch using Google Colab with GPU acceleration. The complete training process took approximately 100 epochs with early stopping patience of 50 epochs.

**Training Notebook**: [View on Google Colab](https://colab.research.google.com/drive/1hucbOrUUPywGdauUgcKgS6BNY2t1PlOA)

The notebook includes:
- Dataset loading from Google Drive
- GPU configuration and setup
- Model training with custom hyperparameters
- Model evaluation and validation
- Results visualization
- Model export and download

**Key Training Parameters**:
- Base Model: yolov8n.pt (pre-trained on COCO)
- Epochs: 100 (with early stopping)
- Batch Size: 16
- Learning Rate: 0.01
- Image Size: 640x640
- Device: CUDA GPU

All training results, including loss curves, confusion matrices, and validation predictions, are saved in the `fruits_vegetables_model_v1/` directory.

## 📦 Installation

**Note**: The `streamlit_app/` folder is fully independent and self-contained. You can copy this entire folder anywhere and it will work.

1. Navigate to the streamlit_app directory:
```bash
cd streamlit_app
```

2. **Download the model and dataset** (if not already present):

   - **Download the model** from [this Google Drive link](https://drive.google.com/file/d/1ECC5BHKK3dglDdCtJYA5H0m2xu3uQr4Z/view?usp=sharing):
     - Extract the model file and place it as `models/best.pt` in the root directory
     - The model weights should also be placed in the `fruits_vegetables_model_v1/weights/` folder as `best.pt`

   - **Get the dataset** (if required) from the same link above:
     - The dataset should be extracted to the `dataset_fruits_vegies/` folder
     - Note that the dataset is large and may not be needed for basic model inference

3. (Optional) Create and activate a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux
# OR
venv\Scripts\activate  # On Windows
```

4. Install dependencies:
```bash
pip install -r requirements.txt
```

**Requirements include:**
- streamlit
- opencv-python
- numpy
- ultralytics (YOLOv8)
- Pillow
- plotly
- pandas

## 🚀 Usage

1. **Model Setup:**
   - The application uses a custom-trained model: `models/best.pt`
   - Model was trained on 7,044 images of fruits and vegetables
   - Training details available in the Model Training tab within the app

2. **Launch the application:**
   ```bash
   streamlit run app.py
   ```
   Or use the quick launch script:
   ```bash
   ./run.sh
   ```

3. **Open in browser:**
   - Navigate to http://localhost:8501

4. **Configure settings:**
   - Set your daily calorie goal in the sidebar
   - Default is 2000 kcal (adjustable from 1000-5000)

5. **Analyze your food:**
   - Upload an image containing fruits or vegetables
   - View results across four comprehensive tabs:
     - **Overview**: Quick metrics and charts
     - **Detailed Analysis**: Per-item nutrition breakdown
     - **Insights**: Health score and recommendations
     - **Model Training**: Training performance and visualizations

## ✅ Verification

To verify your installation is correct:

1. **Check required files exist:**
   ```bash
   ls models/best.pt                      # Should show the model file (6.3 MB)
   ls fruits_vegetables_model_v1/         # Should show training results
   ls dataset_fruits_vegies/              # Should show dataset folder
   ```

2. **Test model loading:**
   ```bash
   python3 -c "from ultralytics import YOLO; model = YOLO('models/best.pt'); print('Model loaded successfully!')"
   ```

3. **Launch the app** and check that it loads without errors

## 📁 Project Structure

```
streamlit_app/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                      # This file
├── run.sh                         # Quick launch script
├── models/                        # Model directory
│   └── best.pt                    # Production model (6.3 MB)
├── fruits_vegetables_model_v1/    # Training metrics and visualizations
│   ├── results.csv                # Training metrics per epoch (100 epochs)
│   ├── results.png                # Training overview graphs
│   ├── args.yaml                  # Training configuration
│   ├── confusion_matrix.png       # Raw confusion matrix
│   ├── confusion_matrix_normalized.png  # Normalized confusion matrix
│   ├── BoxF1_curve.png           # F1-Confidence curve
│   ├── BoxPR_curve.png           # Precision-Recall curve
│   ├── BoxP_curve.png            # Precision-Confidence curve
│   ├── BoxR_curve.png            # Recall-Confidence curve
│   ├── labels.jpg                # Dataset label distribution
│   ├── train_batch*.jpg          # Sample training batches
│   ├── val_batch*_labels.jpg     # Validation ground truth
│   ├── val_batch*_pred.jpg       # Validation predictions
│   └── weights/                  # Model checkpoints (optional)
│       ├── best.pt               # Best model weights
│       ├── last.pt               # Latest model weights
│       └── epoch*.pt             # Epoch checkpoints
├── dataset_fruits_vegies/         # Dataset directory
│   ├── train/                    # 5,555 training images + labels
│   ├── valid/                    # 536 validation images + labels
│   ├── test/                     # 953 test images + labels
│   ├── data.yaml                 # Dataset configuration
│   └── README.md                 # Dataset documentation
└── venv/                          # Virtual environment (optional)
```

## 🔬 How It Works

### Detection Pipeline
1. **Image Upload**: User uploads food image (PNG, JPG, JPEG)
2. **AI Processing**: Custom-trained YOLOv8 model analyzes the image
3. **Object Detection**: YOLO identifies and localizes fruits/vegetables with bounding boxes
4. **Nutrition Calculation**: Retrieves nutritional data for each detected item (calories, protein, carbs, fat, fiber)
5. **Visualization**: Generates interactive charts, metrics, and annotated images

### Analysis Tabs

#### 📊 Overview Tab
- Side-by-side image comparison
- Key metrics (calories, protein, carbs, fat)
- Calorie distribution pie chart
- Macronutrient breakdown bar chart

#### 🔬 Detailed Analysis Tab
- Expandable cards for each detected item
- Complete nutritional information
- Detection confidence visualization
- Category identification
- Mini macro pie charts

#### 📈 Insights Tab
- Health score gauge (0-100)
- Nutritional balance progress bars
- Daily calorie progress tracking
- Item count and confidence metrics
- AI-powered recommendations

#### 🎯 Model Training Tab
- **Training Overview**: 5 key metrics at-a-glance (Total Epochs, Best mAP@50, Final Precision, Recall, mAP@50-95)
- **Model Evaluation Curves**: 
  - F1-Confidence Curve
  - Precision-Recall Curve
  - Precision-Confidence Curve
  - Recall-Confidence Curve
- **Confusion Matrix & Results**: Normalized confusion matrix and training results overview
- **Data Distribution**: Label distribution across 32 classes
- **Training Samples**: Visual inspection of annotated training batches
- **Validation Predictions**: Ground truth vs predictions comparison for 3 validation batches

## 🎨 Visualizations

- **Pie Charts**: Calorie distribution and macro breakdowns
- **Bar Charts**: Item-by-item calorie comparison
- **Gauge Chart**: Overall health score indicator
- **Progress Bars**: Macro targets and detection confidence
- **Metrics Cards**: Key statistics at a glance

## 📝 Technical Notes

### Model Details
- **Architecture**: YOLOv8n (YOLOv8 Nano - lightweight and fast)
- **Base Model**: yolov8n.pt (pre-trained on COCO)
- **Classes**: 32 fruits and vegetables
- **Training Dataset**: 7,044 images (5,555 train, 536 validation, 953 test)
- **Training Platform**: Google Colab with GPU (CUDA)
- **Training Configuration**:
  - Epochs: 100
  - Image Size: 640x640 pixels
  - Batch Size: 16
  - Optimizer: Auto
  - Learning Rate: 0.01
  - Momentum: 0.937
  - Weight Decay: 0.0005
  - Warmup Epochs: 3.0
  - Patience: 50 (early stopping)
  - Save Period: Every 10 epochs
- **Dataset Source**: Roboflow Universe (CC BY 4.0 License)
- **Training Notebook**: [Google Colab](https://colab.research.google.com/drive/1hucbOrUUPywGdauUgcKgS6BNY2t1PlOA)
- **Performance**: Best mAP@50 achieved during 100 epochs of training

### Nutritional Information
- All nutritional values are per 100g servings
- Includes: Calories, Protein, Carbohydrates, Fat, and Fiber
- Categorized by type: Fruit, Vegetable, or Protein
- Macro targets: Protein (50g), Carbs (130g), Fat (65g), Fiber (25g)

### Application Features
- Real-time object detection with bounding boxes
- Detection confidence scores for each identified item
- Health score calculation based on food category and fiber content
- Interactive visualizations using Plotly
- Streamlit caching for optimal model loading performance

### Dataset Information
- Dataset sourced from **Roboflow Universe** (see Dataset Source section above)
- **Preprocessing**: Auto-orientation and resize to 640x640 pixels
- **Annotations**: Normalized YOLO format (class_id, center_x, center_y, width, height)
- **License**: CC BY 4.0 - allows commercial use, modification, and distribution

## 🔗 Additional Resources

### Model & Training
- **Production Model**: `models/best.pt` (used by the application, 6.3 MB)
- **Training Notebook**: [Google Colab - Model Training](https://colab.research.google.com/drive/1hucbOrUUPywGdauUgcKgS6BNY2t1PlOA) - Complete training process with GPU
- **Training Results**: `fruits_vegetables_model_v1/` - All training metrics and visualizations
- **Model Checkpoints**: `fruits_vegetables_model_v1/weights/` - Training checkpoints including best.pt and epoch weights

### Dataset
- **Dataset Documentation**: `dataset_fruits_vegies/README.md` - Detailed dataset information
- **Dataset Source**: [Roboflow Universe](https://universe.roboflow.com/calories/fruits-and-veg-2-x027v/dataset/2) - Original dataset on Roboflow

---

**Note**: The `streamlit_app/` directory is fully self-contained and independent. All required files (model, dataset, training results) are included within this folder.
