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

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "crime_model_v3.pth"
)

VIDEO_PATH = os.path.join(
    BASE_DIR,
    "input",
    "shooting.mp4"
)


# ============================================================
# SETTINGS
# ============================================================

IMAGE_SIZE = 224
SAMPLE_COUNT = 20

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# IMPORTANT CLASS ORDER
# ============================================================

CLASS_NAMES = [
    "Chain_Snatching",
    "Fighting",
    "Normal",
    "Robbery_Burglary",
    "Shooting",
    "Vandalism"
]


# ============================================================
# DISPLAY NAMES
# ============================================================

DISPLAY_NAMES = {
    "Chain_Snatching": "CHAIN SNATCHING",
    "Fighting": "FIGHTING",
    "Normal": "NORMAL",
    "Robbery_Burglary": "ROBBERY / BURGLARY",
    "Shooting": "SHOOTING",
    "Vandalism": "VANDALISM"
}


# ============================================================
# TRANSFORM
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
# CREATE MODEL
# ============================================================

def create_model():

    model = models.resnet18(
        weights=None
    )

    number_of_features = (
        model.fc.in_features
    )

    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(
            number_of_features,
            len(CLASS_NAMES)
        )
    )

    return model


# ============================================================
# LOAD V3 MODEL
# ============================================================

def load_model():

    print("=" * 65)
    print("V3 SHOOTING VIDEO TEST")
    print("=" * 65)

    print("\nModel:")
    print(MODEL_PATH)

    print("\nVideo:")
    print(VIDEO_PATH)

    print("\nDevice:")
    print(DEVICE)

    if not os.path.exists(MODEL_PATH):

        raise FileNotFoundError(
            f"\nV3 model not found:\n{MODEL_PATH}"
        )

    if not os.path.exists(VIDEO_PATH):

        raise FileNotFoundError(
            f"\nVideo not found:\n{VIDEO_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model = create_model()

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.to(DEVICE)

    model.eval()

    return model


# ============================================================
# PREDICT VIDEO
# ============================================================

def test_video(model):

    cap = cv2.VideoCapture(
        VIDEO_PATH
    )

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open shooting.mp4"
        )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if fps <= 0:
        fps = 30.0

    duration = (
        total_frames / fps
    )

    sample_count = min(
        SAMPLE_COUNT,
        total_frames
    )

    frame_positions = torch.linspace(
        0,
        total_frames - 1,
        sample_count
    ).long().tolist()

    class_counts = {
        class_name: 0
        for class_name in CLASS_NAMES
    }

    probability_sums = {
        class_name: 0.0
        for class_name in CLASS_NAMES
    }

    successful_frames = 0

    print("\n")
    print("=" * 65)
    print("ANALYZING VIDEO")
    print("=" * 65)

    for frame_position in frame_positions:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_position
        )

        success, frame = cap.read()

        if not success:
            continue

        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(
            frame_rgb
        )

        tensor = transform(
            image
        ).unsqueeze(
            0
        ).to(
            DEVICE
        )

        with torch.no_grad():

            output = model(
                tensor
            )

            probabilities = torch.softmax(
                output,
                dim=1
            )[0]

        predicted_index = int(
            torch.argmax(
                probabilities
            )
        )

        predicted_class = CLASS_NAMES[
            predicted_index
        ]

        class_counts[
            predicted_class
        ] += 1

        for index, class_name in enumerate(
            CLASS_NAMES
        ):

            probability_sums[
                class_name
            ] += float(
                probabilities[index]
            )

        successful_frames += 1

    cap.release()

    if successful_frames == 0:

        raise RuntimeError(
            "No frames could be analyzed."
        )

    # --------------------------------------------------------
    # AVERAGE PROBABILITIES
    # --------------------------------------------------------

    average_probabilities = {}

    for class_name in CLASS_NAMES:

        average_probabilities[
            class_name
        ] = (
            probability_sums[
                class_name
            ]
            /
            successful_frames
        )

    # --------------------------------------------------------
    # SORT RESULTS
    # --------------------------------------------------------

    sorted_results = sorted(
        average_probabilities.items(),
        key=lambda x: x[1],
        reverse=True
    )

    majority_results = sorted(
        class_counts.items(),
        key=lambda x: x[1],
        reverse=True
    )

    final_class = sorted_results[0][0]

    final_probability = sorted_results[0][1]

    majority_class = majority_results[0][0]

    majority_count = majority_results[0][1]

    majority_percentage = (
        majority_count
        /
        successful_frames
    ) * 100

    # ========================================================
    # RESULTS
    # ========================================================

    print("\n")
    print("=" * 65)
    print("VIDEO INFORMATION")
    print("=" * 65)

    print(
        f"Total frames : {total_frames}"
    )

    print(
        f"FPS          : {fps:.2f}"
    )

    print(
        f"Duration     : {duration:.2f} seconds"
    )

    print(
        f"Frames tested: {successful_frames}"
    )

    # ========================================================
    # AVERAGE AI PROBABILITY
    # ========================================================

    print("\n")
    print("=" * 65)
    print("AVERAGE AI PROBABILITY")
    print("=" * 65)

    for class_name, probability in sorted_results:

        print(
            f"{DISPLAY_NAMES[class_name]:25s} "
            f"{probability * 100:.2f}%"
        )

    # ========================================================
    # FRAME VOTE SUMMARY
    # ========================================================

    print("\n")
    print("=" * 65)
    print("FRAME VOTE SUMMARY")
    print("=" * 65)

    for class_name, count in majority_results:

        percentage = (
            count
            /
            successful_frames
        ) * 100

        print(
            f"{DISPLAY_NAMES[class_name]:25s} "
            f"{count:2d}/{successful_frames} "
            f"({percentage:.1f}%)"
        )

    # ========================================================
    # FINAL RESULT
    # ========================================================

    print("\n")
    print("=" * 65)
    print("V3 FINAL VIDEO RESULT")
    print("=" * 65)

    print(
        f"\nAverage Probability:"
    )

    print(
        f"  {DISPLAY_NAMES[final_class]}"
        f" = "
        f"{final_probability * 100:.2f}%"
    )

    print(
        f"\nMajority Frame Prediction:"
    )

    print(
        f"  {DISPLAY_NAMES[majority_class]}"
        f" = "
        f"{majority_count}/{successful_frames}"
        f" frames "
        f"({majority_percentage:.1f}%)"
    )

    print("\n")

    if final_class == "Shooting":

        print(
            "✅ V3 recognizes this video "
            "as SHOOTING."
        )

    else:

        print(
            "❌ V3 still does NOT recognize "
            "this video as SHOOTING."
        )

        print(
            f"V3 predicted: "
            f"{DISPLAY_NAMES[final_class]}"
        )

    print("\n")
    print("=" * 65)
    print("TEST COMPLETED")
    print("=" * 65)


# ============================================================
# MAIN
# ============================================================

def main():

    model = load_model()

    test_video(
        model
    )


if __name__ == "__main__":

    main()
    