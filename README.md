# Medicinal Plant Identification Using Deep Learning

## Project Overview

This project is a deep learning-based medicinal plant identification system that uses computer vision to recognize medicinal plants from images.

The system uses a Vision Transformer (ViT) model to classify plant images into 40 medicinal plant categories. It provides a web-based interface where users can upload plant images or select demo images to obtain predictions.

## Key Features

- Identification of 40 medicinal plant classes.
- Image-based plant classification using a Vision Transformer (ViT).
- Flask-based web application.
- Image upload and demo image prediction.
- Display of predicted plant names and related information.
- YOLO-based object detection components for plant image analysis.

## Technologies Used

- **Programming Language:** Python
- **Deep Learning:** PyTorch, Torchvision
- **Model Architecture:** Vision Transformer (ViT)
- **Object Detection:** YOLO
- **Web Framework:** Flask
- **Libraries:** Transformers, NumPy, Pillow, Scikit-learn
- **Frontend:** HTML, CSS, JavaScript

## Project Structure

```text
medicinal-plant-identification/
│
├── app/
│   ├── app.py
│   ├── inference.py
│   ├── plant_information.json
│   ├── templates/
│   └── static/
│       ├── demo_all/
│       ├── css/
│       └── js/
│
├── data_splits/
├── evaluation_results/
├── evaluation_results_correct/
├── evaluation_results_external/
├── notebook/
├── paper/
├── report/
├── screenshort/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd medicinal-plant-identification
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Add the trained model files

The trained model checkpoints are not included in this repository because of their large file sizes.

Place the required trained model files in the appropriate `models/` directories. The model paths must match those configured in the application and inference scripts.

### 6. Run the application

```bash
python .\app\app.py
```

Open the following URL in your browser:

```text
http://127.0.0.1:5000
```

## Model Information

The project uses a Vision Transformer (ViT) architecture for medicinal plant image classification across 40 classes.

The application also contains YOLO-based components for object detection and image analysis.

## Evaluation

The repository contains evaluation reports and visualizations, including:

- Classification reports
- Confusion matrices
- Prediction results
- External dataset evaluation outputs

Refer to the `evaluation_results/` and `evaluation_results_external/` directories for available evaluation artifacts.

## Future Enhancements

- Improve classification accuracy and robustness.
- Expand the medicinal plant dataset.
- Enhance the web interface.
- Integrate additional plant information.
- Deploy the application as an online platform.

## Authors

Developed as an academic project on medicinal plant identification using deep learning.