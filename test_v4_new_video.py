import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import numpy as np

# ============================================================
# SETTINGS
# ============================================================

VIDEO_PATH = r"C:\Users\ranjitha\Desktop\AI_Crime_Detection\input\normal1.mp4"

MODEL_PATH = r"C:\Users\ranjitha\Desktop\AI_Crime_Detection\models\crime_model_v4.pth"

IMAGE_SIZE = 224
SAMPLE_COUNT = 20

CLASS_NAMES = [
    "Chain_Snatching",
    "Fighting",
    "Normal",
    "Robbery_Burglary",
    "Vandalism"
]

DISPLAY_NAMES = {
    "Chain_Snatching": "CHAIN SNATCHING",
    "Fighting": "FIGHTING",
    "Normal": "NORMAL",
    "Robbery_Burglary": "ROBBERY / BURGLARY",
    "Vandalism": "VANDALISM"
}

# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 65)
print("V4 NEW VIDEO TEST")
print("=" * 65)

print(f"Device : {device}")
print(f"Video  : {VIDEO_PATH}")
print(f"Model  : {MODEL_PATH}")

# ============================================================
# CHECK FILES
# ============================================================

if not os.path.exists(VIDEO_PATH):
    print("\nERROR: Video not found!")
    print(VIDEO_PATH)
    input("\nPress Enter to exit...")
    raise SystemExit

if not os.path.exists(MODEL_PATH):
    print("\nERROR: V4 model not found!")
    print(MODEL_PATH)
    input("\nPress Enter to exit...")
    raise SystemExit

# ============================================================
# LOAD V4 MODEL
# ============================================================

print("\nLoading V4 ResNet18 model...")

model = models.resnet18(weights=None)

number_of_features = model.fc.in_features

model.fc = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(
        number_of_features,
        len(CLASS_NAMES)
    )
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

if isinstance(checkpoint, dict):

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    else:
        state_dict = checkpoint

else:
    state_dict = checkpoint

model.load_state_dict(state_dict)

model.to(device)
model.eval()

print("V4 model loaded successfully.")

# ============================================================
# IMAGE TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],

        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])

# ============================================================
# OPEN VIDEO
# ============================================================

cap = cv2.VideoCapture(
    VIDEO_PATH
)

if not cap.isOpened():

    print("\nERROR: Could not open video.")

    input("\nPress Enter to exit...")
    raise SystemExit

total_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)

fps = cap.get(
    cv2.CAP_PROP_FPS
)

if fps <= 0:
    fps = 30

duration = total_frames / fps

print("\nVIDEO INFORMATION")
print("-" * 65)

print(
    f"Total frames : {total_frames}"
)

print(
    f"FPS          : {fps:.2f}"
)

print(
    f"Duration     : {duration:.2f} seconds"
)

# ============================================================
# SAMPLE FRAMES
# ============================================================

sample_indices = np.linspace(
    0,
    total_frames - 1,
    SAMPLE_COUNT,
    dtype=int
)

all_probabilities = []

print("\nANALYZING NEW VIDEO...")
print("-" * 65)

with torch.no_grad():

    for frame_number, frame_index in enumerate(
        sample_indices,
        start=1
    ):

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_index)
        )

        ret, frame = cap.read()

        if not ret:

            print(
                f"Frame {frame_number:02d} "
                f"| Could not read"
            )

            continue

        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(
            frame_rgb
        )

        image_tensor = transform(
            image
        ).unsqueeze(0).to(device)

        outputs = model(
            image_tensor
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]

        probabilities = (
            probabilities
            .cpu()
            .numpy()
        )

        all_probabilities.append(
            probabilities
        )

        predicted_index = int(
            np.argmax(probabilities)
        )

        predicted_class = CLASS_NAMES[
            predicted_index
        ]

        confidence = (
            probabilities[
                predicted_index
            ] * 100
        )

        print(
            f"Frame {frame_number:02d} | "
            f"{DISPLAY_NAMES[predicted_class]:22s} | "
            f"{confidence:6.2f}%"
        )

cap.release()

# ============================================================
# CHECK RESULTS
# ============================================================

if len(all_probabilities) == 0:

    print("\nNo frames were analyzed.")

    input("\nPress Enter to exit...")
    raise SystemExit

probabilities_array = np.array(
    all_probabilities
)

# ============================================================
# AVERAGE PROBABILITIES
# ============================================================

average_probabilities = (
    probabilities_array.mean(
        axis=0
    )
)

# ============================================================
# FRAME VOTES
# ============================================================

frame_predictions = np.argmax(
    probabilities_array,
    axis=1
)

vote_counts = np.bincount(
    frame_predictions,
    minlength=len(CLASS_NAMES)
)

# ============================================================
# AVERAGE PROBABILITY
# ============================================================

print("\n")
print("=" * 65)
print("AVERAGE AI PROBABILITY")
print("=" * 65)

sorted_indices = np.argsort(
    average_probabilities
)[::-1]

for index in sorted_indices:

    class_name = CLASS_NAMES[index]

    print(
        f"{DISPLAY_NAMES[class_name]:22s} "
        f"{average_probabilities[index] * 100:6.2f}%"
    )

# ============================================================
# FRAME VOTES
# ============================================================

print("\n")
print("=" * 65)
print("FRAME VOTE SUMMARY")
print("=" * 65)

for index in sorted_indices:

    class_name = CLASS_NAMES[index]

    votes = vote_counts[index]

    percentage = (
        votes /
        len(frame_predictions)
    ) * 100

    print(
        f"{DISPLAY_NAMES[class_name]:22s} "
        f"{votes:2d}/{len(frame_predictions)} "
        f"({percentage:5.1f}%)"
    )

# ============================================================
# FINAL RESULT
# ============================================================

average_prediction_index = int(
    np.argmax(
        average_probabilities
    )
)

vote_prediction_index = int(
    np.argmax(
        vote_counts
    )
)

average_prediction = CLASS_NAMES[
    average_prediction_index
]

vote_prediction = CLASS_NAMES[
    vote_prediction_index
]

# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n")
print("=" * 65)
print("FINAL V4 VIDEO RESULT")
print("=" * 65)

print(
    f"\nAverage Probability Prediction : "
    f"{DISPLAY_NAMES[average_prediction]}"
)

print(
    f"Average Probability Confidence : "
    f"{average_probabilities[average_prediction_index] * 100:.2f}%"
)

print(
    f"\nMajority Frame Prediction      : "
    f"{DISPLAY_NAMES[vote_prediction]}"
)

print(
    f"Majority Frame Votes           : "
    f"{vote_counts[vote_prediction_index]}/"
    f"{len(frame_predictions)}"
)

print("\n")
print("=" * 65)

print("EXPECTED CATEGORY : normal")

print(
    f"V4 PREDICTION     : "
    f"{DISPLAY_NAMES[average_prediction]}"
)

if average_prediction == "normal":

    print("\nRESULT: CORRECT ✅")

else:

    print("\nRESULT: INCORRECT ❌")

print("=" * 65)

input("\nPress Enter to exit...")