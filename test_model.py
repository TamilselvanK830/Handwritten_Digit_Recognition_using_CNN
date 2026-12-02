
import torch
from model import DigitCNN

# Create model
model = DigitCNN()

# Create a sample image
sample_image = torch.randn(1, 1, 28, 28)

# Pass image through CNN
output = model(sample_image)

print("Input shape:", sample_image.shape)
print("Output shape:", output.shape)

# Predict digit
predicted_digit = torch.argmax(output, dim=1)

print("Predicted digit:", predicted_digit.item())
