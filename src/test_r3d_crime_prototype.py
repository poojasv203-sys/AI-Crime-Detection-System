import cv2
import torch
import torch.nn as nn

from torchvision.models.video import r3d_18, R3D_18_Weights


# ============================================================
# SETTINGS
# ============================================================

VIDEO = "input/cctv_video.mp4"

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

model = r3d_18(weights=weights)

# Get original feature size
num_features = model.fc.in_features

# Replace final layer with 5-class crime classifier
model.fc = nn.Linear(
    num_features,
    len(CLASS_NAMES)
)

model = model.to(device)

model.eval()

print("R3D-18 loaded successfully.")
print("Number of classes:", len(CLASS_NAMES))


# ============================================================
# R3D PREPROCESSING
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

    # OpenCV:
    # BGR
    #
    # Model:
    # RGB

    frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    frames.append(frame)


cap.release()


print()
print("Frames collected:", len(frames))


# ============================================================
# CHECK FRAME COUNT
# ============================================================

if len(frames) < CLIP_LENGTH:

    raise RuntimeError(
        f"Video contains only {len(frames)} frames. "
        f"At least {CLIP_LENGTH} frames are required."
    )


# ============================================================
# CONVERT FRAMES TO PYTORCH TENSOR
# ============================================================

# Each frame currently:
#
# H x W x C
#
# We first create:
#
# T x H x W x C

video_array = torch.from_numpy(
    __import__("numpy").array(frames)
)

print(
    "Raw video tensor:",
    video_array.shape
)


# ============================================================
# CONVERT TO R3D TRANSFORM FORMAT
# ============================================================

# Current:
#
# T x H x W x C
#
# R3D video transform expects:
#
# B x T x C x H x W
#
# So:
#
# T x H x W x C
#       ↓
# T x C x H x W
#       ↓
# B x T x C x H x W


video_tensor = video_array.permute(
    0,
    3,
    1,
    2
)


# Add batch dimension

video_tensor = video_tensor.unsqueeze(0)


print(
    "Before preprocessing:",
    video_tensor.shape
)


# ============================================================
# APPLY R3D VIDEO PREPROCESSING
# ============================================================

video_tensor = preprocess(
    video_tensor
)


print(
    "After preprocessing:",
    video_tensor.shape
)


# ============================================================
# CHECK R3D INPUT FORMAT
# ============================================================

# torchvision's R3D preprocessing normally returns:
#
# B x C x T x H x W
#
# We check the shape here.

if video_tensor.ndim != 5:

    raise RuntimeError(
        f"Unexpected R3D tensor shape: "
        f"{video_tensor.shape}"
    )


print(
    "R3D input shape:",
    video_tensor.shape
)


# Move to CPU/GPU

video_tensor = video_tensor.to(device)


# ============================================================
# RUN INFERENCE
# ============================================================

print()
print("Running inference...")

with torch.no_grad():

    output = model(
        video_tensor
    )

    probabilities = torch.softmax(
        output,
        dim=1
    )


# ============================================================
# GET PREDICTION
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
print("       R3D-18 CRIME PROTOTYPE")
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
    "Prediction:",
    predicted_class
)

print(
    f"Confidence: {confidence:.2f}%"
)

print()

print("Class probabilities:")
print("----------------------------------------")


for i, class_name in enumerate(CLASS_NAMES):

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