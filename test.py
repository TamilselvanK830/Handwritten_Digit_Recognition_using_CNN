
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

from model import DigitCNN


# 1. Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# 2. Load testing dataset
transform = transforms.ToTensor()

test_dataset = datasets.MNIST(
    root="./dataset",
    train=False,
    download=True,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)

# 3. Load trained model
model = DigitCNN().to(device)

model.load_state_dict(
    torch.load(
        "./models/digit_model.pth",
        map_location=device
    )
)

model.eval()

# 4. Evaluate model
correct = 0
total = 0

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        total += labels.size(0)

        correct += (predictions == labels).sum().item()

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())


# 5. Print accuracy
accuracy = 100 * correct / total

print("TEST RESULTS")
print("Total test images:", total)
print(f"Test Accuracy: {accuracy:.2f}%")


# 6. Classification report
print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        all_labels,
        all_predictions,
        digits=4
    )
)


# 7. Confusion matrix
cm = confusion_matrix(
    all_labels,
    all_predictions
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=range(10)
)

disp.plot(cmap="Blues")

plt.title("MNIST Confusion Matrix")
plt.tight_layout()

plt.savefig("./outputs/confusion_matrix.png")
plt.show()

print("\nConfusion matrix saved successfully!")
