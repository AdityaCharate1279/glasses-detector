import cv2
import torch
import numpy as np
from torchvision import transforms
from PIL import Image

from model import create_model

# ------------------------
# Configuration
# ------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "Goggles",
    "No_Goggles",
    "Normal_Goggles"
]

MODEL_PATH = "weights/best_model.pth"

# ------------------------
# Load Model
# ------------------------
model = create_model()
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# ------------------------
# Image Transform
# ------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ------------------------
# Webcam
# ------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

print("Press Q to quit.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    image = Image.fromarray(rgb)

    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)

        confidence, prediction = torch.max(probs, dim=1)

    label = CLASS_NAMES[prediction.item()]
    confidence = confidence.item() * 100

    # Color
    if label == "Goggles":
        color = (0, 255, 0)
    elif label == "No_Goggles":
        color = (0, 0, 255)
    else:
        color = (255, 200, 0)

    text = f"{label}: {confidence:.1f}%"

    cv2.putText(
        frame,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )

    cv2.imshow("Goggles Detection", frame)

    key = cv2.waitKey(1)

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
