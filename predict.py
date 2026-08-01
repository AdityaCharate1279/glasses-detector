import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from model import create_model

# ----------------------------
# Configuration
# ----------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "weights/best_model.pth"

CLASS_NAMES = [
    "Goggles",
    "No_Goggles",
    "Normal_Goggles"
]

# ImageNet normalization
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def load_model():
    """Load trained model."""
    model = create_model()

    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


def predict(model, image_path):
    """Predict class of a single image."""

    image = Image.open(image_path).convert("RGB")

    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)

        confidence, prediction = torch.max(probs, dim=1)

    predicted_class = CLASS_NAMES[prediction.item()]
    confidence = confidence.item() * 100

    return predicted_class, confidence


def main():
    parser = argparse.ArgumentParser(
        description="Predict Goggles Class"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to image"
    )

    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.exists():
        print(f"\nImage not found: {image_path}")
        return

    model = load_model()

    prediction, confidence = predict(model, image_path)

    print("\n========== Prediction ==========")
    print(f"Image      : {image_path.name}")
    print(f"Prediction : {prediction}")
    print(f"Confidence : {confidence:.2f}%")
    print("================================")


if __name__ == "__main__":
    main()
