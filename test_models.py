import os
import cv2
import torch
import torch.nn as nn

from torchvision import models, transforms
from PIL import Image


# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"C:\Users\ranjitha\Desktop\AI_Crime_Detection"

FIGHTING_MODEL = os.path.join(
    BASE_DIR,
    "models",
    "fighting_model.pth"
)

CHAIN_MODEL = os.path.join(
    BASE_DIR,
    "models",
    "chain_snatching_model.pth"
)

CRIME_MODEL = os.path.join(
    BASE_DIR,
    "models",
    "crime_model.pth"
)


# ============================================================
# VIDEO TO TEST
# ============================================================

# Change ONLY this path when testing another video.

VIDEO_PATH = os.path.join(
    BASE_DIR,
    "input",
    "normal.mp4"
)


# ============================================================
# SETTINGS
# ============================================================

IMAGE_SIZE = 224

# Number of frames sampled from the video
SAMPLE_COUNT = 20


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("        AI CRIME DETECTION - 3 MODEL TEST")
print("=" * 70)

print()
print("Device:", device)


# ============================================================
# CREATE RESNET18
# ============================================================

def create_resnet(num_classes):

    model = models.resnet18(
        weights=None
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    return model


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(path, name):

    print()
    print("-" * 70)
    print("Loading:", name)
    print("Path:", path)

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"\nModel file not found:\n{path}"
        )

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False
    )

    # --------------------------------------------------------
    # Get state dictionary
    # --------------------------------------------------------

    if isinstance(checkpoint, dict):

        if "state_dict" in checkpoint:

            state = checkpoint["state_dict"]

        elif "model_state_dict" in checkpoint:

            state = checkpoint["model_state_dict"]

        else:

            state = checkpoint

    else:

        state = checkpoint


    # --------------------------------------------------------
    # Remove prefixes
    # --------------------------------------------------------

    cleaned_state = {}

    for key, value in state.items():

        if key.startswith("backbone."):

            key = key[len("backbone."):]

        if key.startswith("module."):

            key = key[len("module."):]

        cleaned_state[key] = value


    # --------------------------------------------------------
    # Detect number of classes
    # --------------------------------------------------------

    if "fc.weight" not in cleaned_state:

        raise RuntimeError(
            f"\nCould not determine number of classes:\n{path}"
        )

    num_classes = cleaned_state[
        "fc.weight"
    ].shape[0]


    print(
        "Detected classes:",
        num_classes
    )


    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = create_resnet(
        num_classes
    )


    # --------------------------------------------------------
    # Load weights
    # --------------------------------------------------------

    model.load_state_dict(
        cleaned_state,
        strict=True
    )

    model.to(device)

    model.eval()

    print("Loaded successfully.")

    return model, num_classes


# ============================================================
# IMAGE TRANSFORM
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (
            IMAGE_SIZE,
            IMAGE_SIZE
        )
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
# PREDICTION
# ============================================================

def predict(model, frame):

    # OpenCV = BGR
    # ResNet/PIL = RGB

    frame_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(
        frame_rgb
    )

    tensor = transform(
        image
    )

    tensor = tensor.unsqueeze(
        0
    ).to(device)


    with torch.no_grad():

        output = model(
            tensor
        )

        probabilities = torch.softmax(
            output,
            dim=1
        )[0]


    return probabilities.cpu()


# ============================================================
# LOAD THREE MODELS
# ============================================================

fighting_model, fighting_classes = load_model(
    FIGHTING_MODEL,
    "Fighting Model"
)


chain_model, chain_classes = load_model(
    CHAIN_MODEL,
    "Chain Snatching Model"
)


crime_model, crime_classes = load_model(
    CRIME_MODEL,
    "3-Class Crime Model"
)


# ============================================================
# MODEL INFORMATION
# ============================================================

print()
print("=" * 70)
print("MODEL INFORMATION")
print("=" * 70)


# ------------------------------------------------------------
# Fighting Model
# ------------------------------------------------------------

print()
print("FIGHTING MODEL")

print(
    "Number of classes:",
    fighting_classes
)

print("Class 0 = Normal")
print("Class 1 = Fighting")


# ------------------------------------------------------------
# Chain Model
# ------------------------------------------------------------

print()
print("CHAIN SNATCHING MODEL")

print(
    "Number of classes:",
    chain_classes
)

print("Class 0 = Normal")
print("Class 1 = Chain Snatching")


# ------------------------------------------------------------
# 3-Class Model
# ------------------------------------------------------------

print()
print("3-CLASS CRIME MODEL")

print(
    "Number of classes:",
    crime_classes
)

print("Class 0 = Normal")
print("Class 1 = Fighting")
print("Class 2 = Chain Snatching")


# ============================================================
# OPEN VIDEO
# ============================================================

print()
print("=" * 70)
print("OPENING VIDEO")
print("=" * 70)


if not os.path.exists(VIDEO_PATH):

    raise FileNotFoundError(
        f"\nVideo not found:\n{VIDEO_PATH}"
    )


cap = cv2.VideoCapture(
    VIDEO_PATH
)


if not cap.isOpened():

    raise RuntimeError(
        "Could not open video:\n"
        + VIDEO_PATH
    )


fps = cap.get(
    cv2.CAP_PROP_FPS
)


frame_count = int(
    cap.get(
        cv2.CAP_PROP_FRAME_COUNT
    )
)


duration = (

    frame_count / fps

    if fps > 0

    else 0
)


print()
print("Video:", VIDEO_PATH)

print(
    "FPS:",
    fps
)

print(
    "Frames:",
    frame_count
)

print(
    "Duration:",
    round(
        duration,
        2
    ),
    "seconds"
)


# ============================================================
# SAMPLE FRAMES
# ============================================================

sample_count = min(
    SAMPLE_COUNT,
    frame_count
)


if sample_count <= 0:

    cap.release()

    raise RuntimeError(
        "Video contains no frames."
    )


indices = torch.linspace(

    0,

    frame_count - 1,

    sample_count

).long().tolist()


# ============================================================
# VIDEO COUNTERS
# ============================================================

# Results from the 3-class model

crime_normal_count = 0
crime_fighting_count = 0
crime_chain_count = 0


# Results from the combined binary models

binary_normal_count = 0
binary_fighting_count = 0
binary_chain_count = 0


processed_count = 0


# ============================================================
# FRAME-BY-FRAME TEST
# ============================================================

print()
print("=" * 70)
print("FRAME-BY-FRAME MODEL TEST")
print("=" * 70)


for number, frame_index in enumerate(
    indices,
    start=1
):

    # --------------------------------------------------------
    # Move video to frame
    # --------------------------------------------------------

    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        frame_index
    )


    success, frame = cap.read()


    if not success:

        print()

        print(
            f"Frame {number:02d}: "
            "Could not read frame"
        )

        continue


    processed_count += 1


    # --------------------------------------------------------
    # Timestamp
    # --------------------------------------------------------

    timestamp = (

        frame_index / fps

        if fps > 0

        else 0
    )


    # ========================================================
    # FIGHTING MODEL
    # ========================================================

    fight_probs = predict(
        fighting_model,
        frame
    )


    fighting_normal_prob = float(
        fight_probs[0]
    )

    fighting_prob = float(
        fight_probs[1]
    )


    if fighting_prob >= fighting_normal_prob:

        fighting_label = "FIGHTING"

        fighting_conf = fighting_prob

    else:

        fighting_label = "NORMAL"

        fighting_conf = fighting_normal_prob


    # ========================================================
    # CHAIN SNATCHING MODEL
    # ========================================================

    chain_probs = predict(
        chain_model,
        frame
    )


    chain_normal_prob = float(
        chain_probs[0]
    )

    chain_prob = float(
        chain_probs[1]
    )


    if chain_prob >= chain_normal_prob:

        chain_label = "CHAIN SNATCHING"

        chain_conf = chain_prob

    else:

        chain_label = "NORMAL"

        chain_conf = chain_normal_prob


    # ========================================================
    # 3-CLASS MODEL
    # ========================================================

    crime_probs = predict(
        crime_model,
        frame
    )


    crime_normal_prob = float(
        crime_probs[0]
    )

    crime_fighting_prob = float(
        crime_probs[1]
    )

    crime_chain_prob = float(
        crime_probs[2]
    )


    # Find highest probability

    crime_prediction = int(
        torch.argmax(
            crime_probs
        )
    )


    if crime_prediction == 0:

        crime_label = "NORMAL"

        crime_conf = crime_normal_prob


    elif crime_prediction == 1:

        crime_label = "FIGHTING"

        crime_conf = crime_fighting_prob


    else:

        crime_label = "CHAIN SNATCHING"

        crime_conf = crime_chain_prob


    # ========================================================
    # BINARY MODEL FINAL DECISION
    # ========================================================

    # Compare the two crime probabilities.

    if (
        fighting_prob >= chain_prob
        and fighting_prob >= 0.50
    ):

        binary_label = "FIGHTING"

        binary_conf = fighting_prob


    elif (
        chain_prob > fighting_prob
        and chain_prob >= 0.50
    ):

        binary_label = "CHAIN SNATCHING"

        binary_conf = chain_prob


    else:

        binary_label = "NORMAL"

        binary_conf = max(
            fighting_normal_prob,
            chain_normal_prob
        )


    # ========================================================
    # UPDATE 3-CLASS COUNTERS
    # ========================================================

    if crime_label == "NORMAL":

        crime_normal_count += 1

    elif crime_label == "FIGHTING":

        crime_fighting_count += 1

    elif crime_label == "CHAIN SNATCHING":

        crime_chain_count += 1


    # ========================================================
    # UPDATE BINARY COUNTERS
    # ========================================================

    if binary_label == "NORMAL":

        binary_normal_count += 1

    elif binary_label == "FIGHTING":

        binary_fighting_count += 1

    elif binary_label == "CHAIN SNATCHING":

        binary_chain_count += 1


    # ========================================================
    # PRINT FRAME RESULT
    # ========================================================

    print()

    print(
        f"Frame {number:02d}"
        f" | {timestamp:5.2f}s"
    )


    # --------------------------------------------------------
    # Fighting Model
    # --------------------------------------------------------

    print(
        f"  Fighting Model : "
        f"{fighting_label:<16}"
        f"{fighting_conf * 100:6.2f}%"
    )


    # --------------------------------------------------------
    # Chain Model
    # --------------------------------------------------------

    print(
        f"  Chain Model    : "
        f"{chain_label:<16}"
        f"{chain_conf * 100:6.2f}%"
    )


    # --------------------------------------------------------
    # 3-Class Model
    # --------------------------------------------------------

    print(
        f"  3-Class Model  : "
        f"{crime_label:<16}"
        f"{crime_conf * 100:6.2f}%"
    )


    print()

    print(
        "      3-Class probabilities:"
    )

    print(
        f"        Normal          : "
        f"{crime_normal_prob * 100:6.2f}%"
    )

    print(
        f"        Fighting        : "
        f"{crime_fighting_prob * 100:6.2f}%"
    )

    print(
        f"        Chain Snatching : "
        f"{crime_chain_prob * 100:6.2f}%"
    )


    # --------------------------------------------------------
    # Binary result
    # --------------------------------------------------------

    print()

    print(
        f"  Binary FINAL : "
        f"{binary_label}"
        f" ({binary_conf * 100:.2f}%)"
    )


    # --------------------------------------------------------
    # 3-class result
    # --------------------------------------------------------

    print(
        f"  3-Class FINAL: "
        f"{crime_label}"
        f" ({crime_conf * 100:.2f}%)"
    )


# ============================================================
# CLOSE VIDEO
# ============================================================

cap.release()


# ============================================================
# VIDEO SUMMARY
# ============================================================

print()
print("=" * 70)
print("VIDEO-LEVEL SUMMARY")
print("=" * 70)


print()

print(
    "Frames tested:",
    processed_count
)


# ============================================================
# 3-CLASS MODEL SUMMARY
# ============================================================

print()
print(
    "3-CLASS MODEL"
)

print(
    f"Normal detections         : "
    f"{crime_normal_count}"
)

print(
    f"Fighting detections       : "
    f"{crime_fighting_count}"
)

print(
    f"Chain Snatching detections: "
    f"{crime_chain_count}"
)


# ============================================================
# BINARY MODEL SUMMARY
# ============================================================

print()
print(
    "BINARY MODELS"
)

print(
    f"Normal detections         : "
    f"{binary_normal_count}"
)

print(
    f"Fighting detections       : "
    f"{binary_fighting_count}"
)

print(
    f"Chain Snatching detections: "
    f"{binary_chain_count}"
)


# ============================================================
# 3-CLASS PERCENTAGES
# ============================================================

if processed_count > 0:

    crime_normal_percentage = (
        crime_normal_count
        / processed_count
    ) * 100


    crime_fighting_percentage = (
        crime_fighting_count
        / processed_count
    ) * 100


    crime_chain_percentage = (
        crime_chain_count
        / processed_count
    ) * 100

else:

    crime_normal_percentage = 0.0

    crime_fighting_percentage = 0.0

    crime_chain_percentage = 0.0


# ============================================================
# BINARY PERCENTAGES
# ============================================================

if processed_count > 0:

    binary_normal_percentage = (
        binary_normal_count
        / processed_count
    ) * 100


    binary_fighting_percentage = (
        binary_fighting_count
        / processed_count
    ) * 100


    binary_chain_percentage = (
        binary_chain_count
        / processed_count
    ) * 100

else:

    binary_normal_percentage = 0.0

    binary_fighting_percentage = 0.0

    binary_chain_percentage = 0.0


# ============================================================
# PRINT PERCENTAGES
# ============================================================

print()

print(
    "3-CLASS MODEL PERCENTAGES"
)

print(
    f"Normal         : "
    f"{crime_normal_percentage:.2f}%"
)

print(
    f"Fighting       : "
    f"{crime_fighting_percentage:.2f}%"
)

print(
    f"Chain Snatching: "
    f"{crime_chain_percentage:.2f}%"
)


print()

print(
    "BINARY MODEL PERCENTAGES"
)

print(
    f"Normal         : "
    f"{binary_normal_percentage:.2f}%"
)

print(
    f"Fighting       : "
    f"{binary_fighting_percentage:.2f}%"
)

print(
    f"Chain Snatching: "
    f"{binary_chain_percentage:.2f}%"
)


# ============================================================
# FINAL RESULT FROM 3-CLASS MODEL
# ============================================================

print()
print("=" * 70)
print("FINAL VIDEO CLASSIFICATION")
print("=" * 70)


if processed_count == 0:

    final_label = "UNKNOWN"

    final_percentage = 0.0


elif (
    crime_fighting_count >= crime_normal_count
    and
    crime_fighting_count >= crime_chain_count
):

    final_label = "FIGHTING"

    final_percentage = (
        crime_fighting_percentage
    )


elif (
    crime_chain_count >= crime_normal_count
    and
    crime_chain_count >= crime_fighting_count
):

    final_label = "CHAIN SNATCHING"

    final_percentage = (
        crime_chain_percentage
    )


else:

    final_label = "NORMAL"

    final_percentage = (
        crime_normal_percentage
    )


print()

print(
    "FINAL RESULT:",
    final_label
)

print(
    f"Evidence: "
    f"{final_percentage:.2f}% "
    f"of sampled frames"
)


# ============================================================
# COMPLETED
# ============================================================

print()
print("=" * 70)
print("TEST COMPLETED")
print("=" * 70)