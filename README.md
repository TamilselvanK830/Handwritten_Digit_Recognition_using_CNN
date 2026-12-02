# Handwritten Digit Recognition using CNN

## Project Overview

This project uses a Convolutional Neural Network (CNN) to recognize handwritten digits from 0 to 9 using the MNIST dataset.

The model is developed using PyTorch and trained on 60,000 handwritten digit images. It is evaluated using 10,000 test images.

## Technologies Used

- Python
- PyTorch
- Torchvision
- CNN (Convolutional Neural Network)
- NumPy
- Matplotlib
- Scikit-learn

## Dataset

**MNIST Dataset**

- Training images: 60,000
- Testing images: 10,000
- Image size: 28 × 28 pixels
- Image type: Grayscale
- Classes: 0 to 9

## Project Structure

```text
Handwritten_Digit_Recognition/
│
├── dataset/
│   └── MNIST/
│
├── models/
│   └── digit_model.pth
│
├── outputs/
│   ├── sample_digits.png
│   └── confusion_matrix.png
│
├── model.py
├── train.py
├── test.py
├── test_model.py
├── predict.py
├── requirements.txt
└── README.md
```

## Tasks Completed

### Task 1: Dataset Preparation

- Downloaded the MNIST dataset.
- Loaded training and testing images.
- Converted images into PyTorch tensors.
- Created DataLoaders.
- Displayed sample handwritten digits.

### Task 2: CNN Model Building

Built a CNN model using PyTorch `nn.Module`.

Layers used:
- Conv2d
- ReLU
- MaxPool2d
- Flatten
- Linear
- Dropout

The output layer contains 10 classes representing digits 0–9.

### Task 3: Model Training

- Loss function: CrossEntropyLoss
- Optimizer: Adam
- Learning rate: 0.001
- Epochs: 5
- Batch size: 64

Training accuracy: **99.02%**

### Task 4: Model Evaluation

Evaluated the trained model using 10,000 test images.

Evaluation metrics:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Final Results

| Metric | Result |
|---|---:|
| Training Accuracy | 99.02% |
| Testing Accuracy | 99.00% |
| Training Images | 60,000 |
| Testing Images | 10,000 |

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project folder:

```bash
cd Handwritten_Digit_Recognition
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

### Train the model

```bash
python train.py
```

### Evaluate the model

```bash
python test.py
```

### Test the CNN architecture

```bash
python test_model.py
```

## Model Output

The trained model is saved at:

```text
models/digit_model.pth
```

Evaluation output is saved at:

```text
outputs/confusion_matrix.png
```

Sample images are saved at:

```text
outputs/sample_digits.png
```

## Conclusion

Successfully developed a Handwritten Digit Recognition system using a Convolutional Neural Network with PyTorch.

The model achieved **99.00% testing accuracy** on the MNIST test dataset.
