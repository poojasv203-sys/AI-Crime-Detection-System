import os
import cv2
import random
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_DATASET = r"D:\AI_Crime_Training_V4"
FRAME_DATASET = r"D:\AI_Crime_Frames_V4"

MODEL_OUTPUT = r"C:\Users\ranjitha\Desktop\AI_Crime_Detection\models\crime_model_v4.pth"

IMAGE_SIZE = 224
FRAMES_PER_VIDEO = 20

BATCH_SIZE = 16
NUM_EPOCHS = 20

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001

RANDOM_SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = [
    "Normal",
    "Fighting",
    "Chain_Snatching",
    "Robbery_Burglary",
    "Vandalism"
]

# ============================================================
# RANDOM SEED
# ============================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

# ============================================================
# PRINT CONFIGURATION
# ============================================================

print("=" * 70)
print("AI CRIME DETECTION - V4 TRAINING")
print("=" * 70)

print(f"\nDevice             : {DEVICE}")
print(f"Video dataset      : {VIDEO_DATASET}")
print(f"Frame dataset      : {FRAME_DATASET}")
print(f"Model output       : {MODEL_OUTPUT}")
print(f"Image size         : {IMAGE_SIZE}")
print(f"Frames/video       : {FRAMES_PER_VIDEO}")
print(f"Batch size         : {BATCH_SIZE}")
print(f"Epochs             : {NUM_EPOCHS}")
print(f"Learning rate      : {LEARNING_RATE}")

print("\nClasses:")
for i, class_name in enumerate(CLASS_NAMES):
    print(f"  {i} -> {class_name}")

# ============================================================
# CHECK DATASET
# ============================================================

if not os.path.exists(VIDEO_DATASET):

    print("\nERROR: V4 video dataset not found!")
    print(VIDEO_DATASET)
    input("\nPress Enter to exit...")
    raise SystemExit

# ============================================================
# CREATE FRAME DATASET
# ============================================================

print("\n")
print("=" * 70)
print("STEP 1 - EXTRACTING FRAMES")
print("=" * 70)

# Create train / val / test folders

for split in ["train", "val", "test"]:

    for class_name in CLASS_NAMES:

        folder = os.path.join(
            FRAME_DATASET,
            split,
            class_name
        )

        os.makedirs(
            folder,
            exist_ok=True
        )

# ------------------------------------------------------------
# Extract frames from videos
# ------------------------------------------------------------

video_extensions = (
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".wmv",
    ".mpeg",
    ".mpg"
)

total_videos_processed = 0
total_frames_saved = 0

for split in ["train", "val", "test"]:

    print(f"\nProcessing {split.upper()} dataset...")

    for class_name in CLASS_NAMES:

        source_folder = os.path.join(
            VIDEO_DATASET,
            split,
            class_name
        )

        output_folder = os.path.join(
            FRAME_DATASET,
            split,
            class_name
        )

        if not os.path.exists(source_folder):
            print(
                f"WARNING: Missing folder: {source_folder}"
            )
            continue

        videos = [
            f for f in os.listdir(source_folder)
            if f.lower().endswith(video_extensions)
        ]

        print(
            f"{class_name:20s}: "
            f"{len(videos)} videos"
        )

        for video_index, video_name in enumerate(
            videos,
            start=1
        ):

            video_path = os.path.join(
                source_folder,
                video_name
            )

            video_id = os.path.splitext(
                video_name
            )[0]

            cap = cv2.VideoCapture(video_path)

            if not cap.isOpened():

                print(
                    f"  WARNING: Could not open "
                    f"{video_name}"
                )

                continue

            total_frames = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            if total_frames <= 0:

                cap.release()

                continue

            # Select evenly distributed frames
            frame_indices = np.linspace(
                0,
                total_frames - 1,
                FRAMES_PER_VIDEO,
                dtype=int
            )

            saved_for_video = 0

            for frame_number, frame_index in enumerate(
                frame_indices
            ):

                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    int(frame_index)
                )

                ret, frame = cap.read()

                if not ret:
                    continue

                frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                image = Image.fromarray(frame)

                output_name = (
                    f"{video_id}"
                    f"_frame_{frame_number:03d}.jpg"
                )

                output_path = os.path.join(
                    output_folder,
                    output_name
                )

                image.save(
                    output_path,
                    quality=95
                )

                saved_for_video += 1
                total_frames_saved += 1

            cap.release()

            total_videos_processed += 1

            if video_index % 25 == 0:

                print(
                    f"  Processed "
                    f"{video_index}/{len(videos)} videos"
                )

print("\nFrame extraction completed.")

print(
    f"Videos processed : "
    f"{total_videos_processed}"
)

print(
    f"Frames saved     : "
    f"{total_frames_saved}"
)

# ============================================================
# DATA AUGMENTATION
# ============================================================

print("\n")
print("=" * 70)
print("STEP 2 - PREPARING IMAGE DATA")
print("=" * 70)

train_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.RandomRotation(
        degrees=10
    ),

    transforms.ColorJitter(
        brightness=0.20,
        contrast=0.20,
        saturation=0.15
    ),

    transforms.RandomResizedCrop(
        IMAGE_SIZE,
        scale=(0.80, 1.0)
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

eval_transform = transforms.Compose([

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
# LOAD IMAGE DATASETS
# ============================================================

train_path = os.path.join(
    FRAME_DATASET,
    "train"
)

val_path = os.path.join(
    FRAME_DATASET,
    "val"
)

test_path = os.path.join(
    FRAME_DATASET,
    "test"
)

train_dataset = datasets.ImageFolder(
    train_path,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    val_path,
    transform=eval_transform
)

test_dataset = datasets.ImageFolder(
    test_path,
    transform=eval_transform
)

print("\nImageFolder class mapping:")

for index, class_name in enumerate(
    train_dataset.classes
):
    print(
        f"  {index} -> {class_name}"
    )

print("\nFrame counts:")

print(
    f"Train      : {len(train_dataset)}"
)

print(
    f"Validation : {len(val_dataset)}"
)

print(
    f"Test       : {len(test_dataset)}"
)

# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

# ============================================================
# CLASS WEIGHTS
# ============================================================

print("\n")
print("=" * 70)
print("STEP 3 - CALCULATING CLASS WEIGHTS")
print("=" * 70)

train_targets = np.array(
    train_dataset.targets
)

class_counts = np.bincount(
    train_targets,
    minlength=len(CLASS_NAMES)
)

print("\nTraining frame counts:")

for index, class_name in enumerate(
    train_dataset.classes
):

    print(
        f"{class_name:20s}: "
        f"{class_counts[index]}"
    )

# Balanced class weights
total_samples = class_counts.sum()

class_weights = (
    total_samples /
    (
        len(CLASS_NAMES) *
        class_counts
    )
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(DEVICE)

print("\nClass weights:")

for index, class_name in enumerate(
    train_dataset.classes
):

    print(
        f"{class_name:20s}: "
        f"{class_weights[index].item():.4f}"
    )

# ============================================================
# CREATE RESNET18
# ============================================================

print("\n")
print("=" * 70)
print("STEP 4 - CREATING RESNET18 MODEL")
print("=" * 70)

try:

    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    print(
        "Loaded ImageNet pretrained ResNet18."
    )

except Exception as error:

    print(
        "\nWARNING: Could not load "
        "ImageNet pretrained weights."
    )

    print(
        f"Reason: {error}"
    )

    print(
        "Using ResNet18 without pretrained weights."
    )

    model = models.resnet18(
        weights=None
    )

# ------------------------------------------------------------
# Replace classifier
# ------------------------------------------------------------

number_of_features = model.fc.in_features

model.fc = nn.Sequential(

    nn.Dropout(
        p=0.4
    ),

    nn.Linear(
        number_of_features,
        len(CLASS_NAMES)
    )
)

model = model.to(DEVICE)

print(
    f"Final classifier outputs: "
    f"{len(CLASS_NAMES)} classes"
)

# ============================================================
# LOSS / OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights,
    label_smoothing=0.05
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2,
    min_lr=1e-7
)

# ============================================================
# TRAINING FUNCTIONS
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(
            DEVICE
        )

        labels = labels.to(
            DEVICE
        )

        optimizer.zero_grad()

        outputs = model(
            images
        )

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item() *
            images.size(0)
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    epoch_loss = (
        running_loss /
        total
    )

    epoch_accuracy = (
        correct /
        total
    ) * 100

    return (
        epoch_loss,
        epoch_accuracy
    )


def evaluate(
    model,
    loader,
    criterion
):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(
                DEVICE
            )

            labels = labels.to(
                DEVICE
            )

            outputs = model(
                images
            )

            loss = criterion(
                outputs,
                labels
            )

            running_loss += (
                loss.item() *
                images.size(0)
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    epoch_loss = (
        running_loss /
        total
    )

    epoch_accuracy = (
        correct /
        total
    ) * 100

    return (
        epoch_loss,
        epoch_accuracy,
        all_labels,
        all_predictions
    )

# ============================================================
# TRAINING
# ============================================================

print("\n")
print("=" * 70)
print("STEP 5 - TRAINING V4")
print("=" * 70)

best_val_accuracy = 0.0
best_epoch = 0

training_history = []

for epoch in range(
    1,
    NUM_EPOCHS + 1
):

    print(
        f"\nEpoch "
        f"{epoch}/{NUM_EPOCHS}"
    )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    train_loss, train_accuracy = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    (
        val_loss,
        val_accuracy,
        _,
        _
    ) = evaluate(
        model,
        val_loader,
        criterion
    )

    # --------------------------------------------------------
    # Scheduler
    # --------------------------------------------------------

    scheduler.step(
        val_accuracy
    )

    current_lr = optimizer.param_groups[0]["lr"]

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    print(
        f"Training Loss     : "
        f"{train_loss:.4f}"
    )

    print(
        f"Training Accuracy : "
        f"{train_accuracy:.2f}%"
    )

    print(
        f"Validation Loss   : "
        f"{val_loss:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{val_accuracy:.2f}%"
    )

    print(
        f"Learning Rate     : "
        f"{current_lr:.7f}"
    )

    training_history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy
    })

    # --------------------------------------------------------
    # Save best model
    # --------------------------------------------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_epoch = epoch

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "image_size": IMAGE_SIZE,
                "frames_per_video": FRAMES_PER_VIDEO,
                "best_val_accuracy": best_val_accuracy,
                "epoch": best_epoch
            },
            MODEL_OUTPUT
        )

        print(
            "\n*** BEST MODEL SAVED ***"
        )

# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\n")
print("=" * 70)
print("STEP 6 - LOADING BEST MODEL")
print("=" * 70)

checkpoint = torch.load(
    MODEL_OUTPUT,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print(
    f"Best epoch           : "
    f"{checkpoint['epoch']}"
)

print(
    f"Best validation acc. : "
    f"{checkpoint['best_val_accuracy']:.2f}%"
)

# ============================================================
# TEST EVALUATION
# ============================================================

print("\n")
print("=" * 70)
print("STEP 7 - TEST DATASET EVALUATION")
print("=" * 70)

(
    test_loss,
    test_accuracy,
    test_labels,
    test_predictions
) = evaluate(
    model,
    test_loader,
    criterion
)

print(
    f"\nTest Loss     : "
    f"{test_loss:.4f}"
)

print(
    f"Test Accuracy : "
    f"{test_accuracy:.2f}%"
)

# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n")
print("=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

report = classification_report(
    test_labels,
    test_predictions,
    target_names=train_dataset.classes,
    digits=4,
    zero_division=0
)

print(report)

# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n")
print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(
    test_labels,
    test_predictions
)

print(
    "\nRows = Actual"
)

print(
    "Columns = Predicted\n"
)

print(
    "Classes:"
)

for index, class_name in enumerate(
    train_dataset.classes
):

    print(
        f"{index} = {class_name}"
    )

print("\n")

print(cm)

# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

cm_path = os.path.join(
    os.path.dirname(MODEL_OUTPUT),
    "confusion_matrix_v4.npy"
)

np.save(
    cm_path,
    cm
)

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("V4 TRAINING COMPLETE")
print("=" * 70)

print(
    f"\nBest Validation Accuracy : "
    f"{best_val_accuracy:.2f}%"
)

print(
    f"Best Epoch               : "
    f"{best_epoch}"
)

print(
    f"Test Accuracy            : "
    f"{test_accuracy:.2f}%"
)

print(
    f"\nModel saved to:"
)

print(
    MODEL_OUTPUT
)

print("\nV4 Classes:")

for class_name in CLASS_NAMES:
    print(
        f"  - {class_name}"
    )

print("\nShooting is NOT included.")

print("\nNext step will be testing V4")
print("on completely NEW videos.")

print("\n" + "=" * 70)