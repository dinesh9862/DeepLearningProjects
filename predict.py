
import torch
from PIL import Image
import torchvision.transforms as transforms

from src.config import DEVICE, OUTPUT_DIR
from src.models.neural_network import NeuralNetwork


# =====================================================
# 1. LOAD THE TRAINED MODEL
# =====================================================

model = NeuralNetwork().to(DEVICE)

model_path = OUTPUT_DIR / "best_neural_network.pth"

model.load_state_dict(
    torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()

print("Trained MNIST model loaded successfully!")
print("Device:", DEVICE)


# =====================================================
# 2. IMAGE PREPROCESSING
# =====================================================

def preprocess_image(image_path):

    # Open image and convert to grayscale
    image = Image.open(image_path).convert("L")

    # Check the image background using its border pixels
    width, height = image.size

    border_pixels = (
        [image.getpixel((x, 0)) for x in range(width)]
        + [image.getpixel((x, height - 1)) for x in range(width)]
        + [image.getpixel((0, y)) for y in range(height)]
        + [image.getpixel((width - 1, y)) for y in range(height)]
    )

    # MNIST expects a dark background and a light digit.
    # Invert images that have a predominantly light background.
    if sum(border_pixels) / len(border_pixels) > 127:
        image = transforms.functional.invert(image)

    # Resize to MNIST dimensions
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor()
    ])

    image_tensor = transform(image)

    # Add batch dimension: [1, 1, 28, 28]
    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor.to(DEVICE)


# =====================================================
# 3. PREDICT THE HANDWRITTEN DIGIT
# =====================================================

def predict_digit(image_path):

    image_tensor = preprocess_image(image_path)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, prediction = probabilities.max(dim=1)

    predicted_digit = prediction.item()
    confidence_score = confidence.item() * 100

    print("\n================================")
    print("HANDWRITTEN DIGIT PREDICTION")
    print("================================")

    print("Image:", image_path)
    print("Predicted Digit:", predicted_digit)
    print(f"Confidence: {confidence_score:.2f}%")

    print("\nProbabilities for each digit:")

    for digit, probability in enumerate(probabilities[0]):

        print(f"Digit {digit}: {probability.item() * 100:.2f}%")


# =====================================================
# 4. RUN PREDICTION
# =====================================================

if __name__ == "__main__":

    image_path = "digit3.png"

    predict_digit(image_path)
