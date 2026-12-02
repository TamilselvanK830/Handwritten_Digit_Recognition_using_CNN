# Handwritten Digit Recognition using CNN

## Description
This project recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN) built with PyTorch.

## Technologies Used
- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Scikit-learn

## Dataset
- MNIST Dataset
- 60,000 Training Images
- 10,000 Testing Images
- Image Size: 28 × 28
- 10 Digit Classes (0–9)

## Project Structure
```text
Handwritten_Digit_Recognition/
│
├── dataset/
├── models/
├── outputs/
├── model.py
├── train.py
├── test.py
├── test_model.py
├── predict.py
├── requirements.txt
└── README.md
```

## Tasks Completed
1. Dataset Preparation
2. CNN Model Building
3. Model Training
4. Model Evaluation

## Model Configuration
- Optimizer: Adam
- Loss Function: CrossEntropyLoss
- Epochs: 5
- Batch Size: 64
- Learning Rate: 0.001

## Results
- Training Accuracy: 99.02%
- Testing Accuracy: 99.00%

## Installation
```bash
pip install -r requirements.txt
```

## Run Project

Train the model:
```bash
python train.py
```

Test the model:
```bash
python test.py
```

## Output
- Trained model: `models/digit_model.pth`
- Sample images: `outputs/sample_digits.png`
- Confusion matrix: `outputs/confusion_matrix.png`
