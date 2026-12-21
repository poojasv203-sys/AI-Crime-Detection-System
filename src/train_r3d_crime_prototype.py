import cv2
import torch
import torch.nn as nn
import numpy as np

from torchvision.models.video import r3d_18, R3D_18_Weights


# ============================================================
# SETTINGS
# ============================================================

VIDEO = "input/cctv_video.mp4"

MODEL_PATH = "models/r3d_crime_prototype.pth"

CLASS_NAMES = [
    "Normal",
    "Fighting",
    "Chain_Snatching",
    "Robbery_Burglary",
    "Vandalism"
]

CLIP_LENGTH = 16


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# LOAD R3D-18
# ============================================================

print("Loading R3D-18...")

weights = R3D_18_Weights.DEFAULT

model = r3d_18(
    weights=None
)

num_features = model.fc.in_features

model.fc = nn.Linear(
    num_features,
    len(CLASS_NAMES)
)


# ============================================================
# LOAD TRAINED CHECKPOINT
# ============================================================

print("Loading trained prototype...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

# Our training script saved:
# {
#     "model_state_dict": ...,
#     "class_names": ...,
#     ...
# }

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # Use class names saved with model if available
    if "class_names" in checkpoint:

        CLASS_NAMES = checkpoint["class_names"]

else:

    # Fallback if checkpoint is only state_dict
    model.load_state_dict(
        checkpoint
    )


model = model.to(device)

model.eval()

print("Trained model loaded successfully.")


# ============================================================
# PREPROCESSING
# ============================================================

preprocess = weights.transforms()


# ============================================================
# OPEN VIDEO
# ============================================================

print()
print("Opening video:", VIDEO)

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():

    raise RuntimeError(
        f"Could not open video: {VIDEO}"
    )


# ============================================================
# READ 16 CONSECUTIVE FRAMES
# ============================================================

frames = []

while len(frames) < CLIP_LENGTH:

    ret, frame = cap.read()

    if not ret:
        break

    # BGR -> RGB
    frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    frames.append(frame)


cap.release()


print()
print(
    "Frames collected:",
    len(frames)
)


# ============================================================
# CHECK FRAME COUNT
# ============================================================

if len(frames) < CLIP_LENGTH:

    raise RuntimeError(
        f"Video contains only "
        f"{len(frames)} frames. "
        f"Need at least {CLIP_LENGTH}."
    )


# ============================================================
# CONVERT TO TENSOR
# ============================================================

# Frames:
#
# T x H x W x C

video_tensor = torch.from_numpy(
    np.array(frames)
)


print(
    "Raw video tensor:",
    video_tensor.shape
)


# ============================================================
# T H W C -> T C H W
# ============================================================

video_tensor = video_tensor.permute(
    0,
    3,
    1,
    2
)


# ============================================================
# ADD BATCH DIMENSION
# ============================================================

# T x C x H x W
#
# ->
#
# B x T x C x H x W

video_tensor = video_tensor.unsqueeze(0)


print(
    "Before preprocessing:",
    video_tensor.shape
)


# ============================================================
# APPLY R3D PREPROCESSING
# ============================================================

video_tensor = preprocess(
    video_tensor
)


print(
    "After preprocessing:",
    video_tensor.shape
)


# ============================================================
# MOVE TO DEVICE
# ============================================================

video_tensor = video_tensor.to(
    device
)


# ============================================================
# INFERENCE
# ============================================================

print()
print("Running trained model inference...")


with torch.no_grad():

    outputs = model(
        video_tensor
    )

    probabilities = torch.softmax(
        outputs,
        dim=1
    )


# ============================================================
# GET TOP PREDICTION
# ============================================================

predicted_index = torch.argmax(
    probabilities,
    dim=1
).item()


predicted_class = CLASS_NAMES[
    predicted_index
]


confidence = (
    probabilities[
        0,
        predicted_index
    ].item()
    * 100
)


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("========================================")
print("       TRAINED R3D-18 V5 TEST")
print("========================================")

print(
    "Video:",
    VIDEO
)

print(
    "Frames processed:",
    len(frames)
)

print()

print(
    "FINAL PREDICTION:",
    predicted_class
)

print(
    f"CONFIDENCE: {confidence:.2f}%"
)

print()

print("ALL CLASS PROBABILITIES")
print("----------------------------------------")


for i, class_name in enumerate(
    CLASS_NAMES
):

    probability = (
        probabilities[
            0,
            i
        ].item()
        * 100
    )

    print(
        f"{class_name:20s}: "
        f"{probability:6.2f}%"
    )


print("========================================")