import os
import cv2
import shutil
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from sklearn.metrics import confusion_matrix, accuracy_score, classification_report


# ============================================================
# CONFIGURATION
# ============================================================

TRAINING_DATASET = r"D:\AI_Crime_Training"
FRAME_DATASET = r"D:\AI_Crime_Frames_V2"

MODEL_OUTPUT = r"models\crime_model_v2.pth"

NUM_FRAMES_PER_VIDEO = 10
IMAGE_SIZE = 224

BATCH_SIZE = 16
NUM_EPOCHS = 15
LEARNING_RATE = 0.0001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "Normal",
    "Fighting",
    "Chain_Snatching",
    "Robbery_Burglary",
    "Shooting",
    "Vandalism"
]


# ============================================================
# PRINT CONFIGURATION
# ============================================================

print("=" * 65)
print("AI CRIME DETECTION - V2 TRAINING")
print("=" * 65)

print("\nTraining dataset:")
print(TRAINING_DATASET)

print("\nFrame dataset:")
print(FRAME_DATASET)

print("\nModel output:")
print(MODEL_OUTPUT)

print("\nDevice:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("GPU not available - training on CPU")


# ============================================================
# CHECK DATASET
# ============================================================

if not os.path.exists(TRAINING_DATASET):
    raise FileNotFoundError(
        f"Training dataset not found:\n{TRAINING_DATASET}"
    )


# ============================================================
# CREATE FRAME DATASET
# ============================================================

def extract_frames_from_video(video_path, output_folder):
    """
    Extract evenly distributed frames from one video.
    """

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Could not open:", video_path)
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return 0

    frame_positions = np.linspace(
        0,
        total_frames - 1,
        NUM_FRAMES_PER_VIDEO,
        dtype=int
    )

    saved = 0

    for i, frame_position in enumerate(frame_positions):

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_position))

        success, frame = cap.read()

        if not success:
            continue

        filename = f"frame_{i:02d}.jpg"
        output_path = os.path.join(output_folder, filename)

        cv2.imwrite(output_path, frame)

        saved += 1

    cap.release()

    return saved


def prepare_frames():

    print("\n")
    print("=" * 65)
    print("EXTRACTING FRAMES FOR V2")
    print("=" * 65)

    # Remove old V2 frame dataset if it exists
    if os.path.exists(FRAME_DATASET):
        print("\nRemoving old V2 frame dataset...")
        shutil.rmtree(FRAME_DATASET)

    os.makedirs(FRAME_DATASET, exist_ok=True)

    split_names = ["train", "val", "test"]

    total_videos = 0
    total_frames = 0

    for split in split_names:

        split_source = os.path.join(TRAINING_DATASET, split)
        split_destination = os.path.join(FRAME_DATASET, split)

        os.makedirs(split_destination, exist_ok=True)

        print(f"\nProcessing {split.upper()}...")

        for class_name in CLASS_NAMES:

            source_class = os.path.join(
                split_source,
                class_name
            )

            destination_class = os.path.join(
                split_destination,
                class_name
            )

            os.makedirs(destination_class, exist_ok=True)

            if not os.path.exists(source_class):
                print(
                    f"WARNING: Missing class folder: "
                    f"{source_class}"
                )
                continue

            video_files = []

            for filename in os.listdir(source_class):

                extension = os.path.splitext(filename)[1].lower()

                if extension in [
                    ".mp4",
                    ".avi",
                    ".mov",
                    ".mkv",
                    ".wmv",
                    ".mpeg",
                    ".mpg"
                ]:
                    video_files.append(filename)

            print(
                f"  {class_name}: "
                f"{len(video_files)} videos"
            )

            for video_index, filename in enumerate(video_files):

                video_path = os.path.join(
                    source_class,
                    filename
                )

                video_name = os.path.splitext(filename)[0]

                video_output_folder = os.path.join(
                    destination_class,
                    video_name
                )

                os.makedirs(
                    video_output_folder,
                    exist_ok=True
                )

                saved = extract_frames_from_video(
                    video_path,
                    video_output_folder
                )

                total_videos += 1
                total_frames += saved

                if (video_index + 1) % 25 == 0:
                    print(
                        f"    Processed "
                        f"{video_index + 1}/"
                        f"{len(video_files)}"
                    )

    print("\n")
    print("=" * 65)
    print("FRAME EXTRACTION COMPLETED")
    print("=" * 65)

    print("Videos processed :", total_videos)
    print("Frames extracted :", total_frames)

    print("\nFrame dataset:")
    print(FRAME_DATASET)


# ============================================================
# TRANSFORMS
# ============================================================

train_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


eval_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# DATA LOADERS
# ============================================================

def create_datasets():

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
        transform=train_transforms
    )

    val_dataset = datasets.ImageFolder(
        val_path,
        transform=eval_transforms
    )

    test_dataset = datasets.ImageFolder(
        test_path,
        transform=eval_transforms
    )

    print("\n")
    print("=" * 65)
    print("DATASET INFORMATION")
    print("=" * 65)

    print("Classes:", train_dataset.classes)

    print("Training frames :", len(train_dataset))
    print("Validation frames:", len(val_dataset))
    print("Test frames :", len(test_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return (
        train_dataset,
        val_dataset,
        test_dataset,
        train_loader,
        val_loader,
        test_loader
    )


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(train_dataset):

    targets = np.array(train_dataset.targets)

    counts = np.bincount(
        targets,
        minlength=len(CLASS_NAMES)
    )

    print("\nTraining frame counts:")

    for index, class_name in enumerate(train_dataset.classes):
        print(
            f"  {class_name:20s}: "
            f"{counts[index]}"
        )

    weights = len(targets) / (
        len(CLASS_NAMES) * counts
    )

    weights = torch.tensor(
        weights,
        dtype=torch.float32
    )

    print("\nClass weights:")

    for index, class_name in enumerate(train_dataset.classes):
        print(
            f"  {class_name:20s}: "
            f"{weights[index]:.4f}"
        )

    return weights.to(DEVICE)


# ============================================================
# MODEL
# ============================================================

def create_model():

    print("\n")
    print("=" * 65)
    print("CREATING RESNET18 MODEL")
    print("=" * 65)

    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    number_of_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(
            number_of_features,
            len(CLASS_NAMES)
        )
    )

    model = model.to(DEVICE)

    return model


# ============================================================
# VALIDATION
# ============================================================

def evaluate(model, loader, criterion):

    model.eval()

    running_loss = 0.0
    predictions = []
    actuals = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            running_loss += (
                loss.item() * images.size(0)
            )

            predicted = torch.argmax(
                outputs,
                dim=1
            )

            predictions.extend(
                predicted.cpu().numpy()
            )

            actuals.extend(
                labels.cpu().numpy()
            )

    average_loss = (
        running_loss / len(loader.dataset)
    )

    accuracy = accuracy_score(
        actuals,
        predictions
    )

    return (
        average_loss,
        accuracy,
        actuals,
        predictions
    )


# ============================================================
# TRAINING
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    criterion
):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    best_val_accuracy = 0.0

    train_losses = []
    val_losses = []

    train_accuracies = []
    val_accuracies = []

    print("\n")
    print("=" * 65)
    print("STARTING V2 TRAINING")
    print("=" * 65)

    for epoch in range(NUM_EPOCHS):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for batch_index, (images, labels) in enumerate(
            train_loader
        ):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            running_loss += (
                loss.item() * images.size(0)
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        train_loss = (
            running_loss / total
        )

        train_accuracy = (
            correct / total
        )

        val_loss, val_accuracy, _, _ = evaluate(
            model,
            val_loader,
            criterion
        )

        scheduler.step(val_accuracy)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        train_accuracies.append(
            train_accuracy
        )

        val_accuracies.append(
            val_accuracy
        )

        print(
            f"\nEpoch {epoch + 1}/{NUM_EPOCHS}"
        )

        print(
            f"Train Loss      : {train_loss:.4f}"
        )

        print(
            f"Train Accuracy  : "
            f"{train_accuracy * 100:.2f}%"
        )

        print(
            f"Val Loss        : {val_loss:.4f}"
        )

        print(
            f"Val Accuracy    : "
            f"{val_accuracy * 100:.2f}%"
        )

        print(
            f"Learning Rate   : "
            f"{optimizer.param_groups[0]['lr']:.7f}"
        )

        # Save only the best V2 model
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "classes":
                        CLASS_NAMES,

                    "val_accuracy":
                        val_accuracy
                },
                MODEL_OUTPUT
            )

            print(
                ">>> Best V2 model saved!"
            )

    return (
        train_losses,
        val_losses,
        train_accuracies,
        val_accuracies,
        best_val_accuracy
    )


# ============================================================
# PLOTS
# ============================================================

def save_training_plots(
    train_losses,
    val_losses,
    train_accuracies,
    val_accuracies
):

    os.makedirs(
        "models",
        exist_ok=True
    )

    epochs = range(
        1,
        len(train_losses) + 1
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        train_losses,
        label="Training Loss"
    )

    plt.plot(
        epochs,
        val_losses,
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("V2 Training and Validation Loss")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        "models/training_loss_v2.png"
    )

    plt.close()

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        train_accuracies,
        label="Training Accuracy"
    )

    plt.plot(
        epochs,
        val_accuracies,
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("V2 Training and Validation Accuracy")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        "models/training_accuracy_v2.png"
    )

    plt.close()

    print("\nTraining plots saved.")


# ============================================================
# CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(
    actuals,
    predictions,
    classes
):

    cm = confusion_matrix(
        actuals,
        predictions
    )

    plt.figure(
        figsize=(10, 8)
    )

    plt.imshow(cm)

    plt.title(
        "V2 Confusion Matrix"
    )

    plt.colorbar()

    tick_positions = np.arange(
        len(classes)
    )

    plt.xticks(
        tick_positions,
        classes,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        tick_positions,
        classes
    )

    for i in range(len(classes)):

        for j in range(len(classes)):

            plt.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center"
            )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()

    plt.savefig(
        "models/confusion_matrix_v2.png"
    )

    plt.close()

    return cm


# ============================================================
# MAIN
# ============================================================

def main():

    # Step 1
    prepare_frames()

    # Step 2
    (
        train_dataset,
        val_dataset,
        test_dataset,
        train_loader,
        val_loader,
        test_loader
    ) = create_datasets()

    # Step 3
    class_weights = calculate_class_weights(
        train_dataset
    )

    # Step 4
    model = create_model()

    # Step 5
    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # Step 6
    (
        train_losses,
        val_losses,
        train_accuracies,
        val_accuracies,
        best_val_accuracy
    ) = train_model(
        model,
        train_loader,
        val_loader,
        criterion
    )

    # Step 7
    save_training_plots(
        train_losses,
        val_losses,
        train_accuracies,
        val_accuracies
    )

    # ========================================================
    # LOAD BEST V2 MODEL
    # ========================================================

    print("\n")
    print("=" * 65)
    print("LOADING BEST V2 MODEL")
    print("=" * 65)

    checkpoint = torch.load(
        MODEL_OUTPUT,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # ========================================================
    # FINAL TEST
    # ========================================================

    test_loss, test_accuracy, actuals, predictions = evaluate(
        model,
        test_loader,
        criterion
    )

    print("\n")
    print("=" * 65)
    print("V2 FINAL TEST RESULTS")
    print("=" * 65)

    print(
        f"Best Validation Accuracy : "
        f"{best_val_accuracy * 100:.2f}%"
    )

    print(
        f"Test Accuracy            : "
        f"{test_accuracy * 100:.2f}%"
    )

    # ========================================================
    # CLASSIFICATION REPORT
    # ========================================================

    print("\nClassification Report:")
    print()

    print(
        classification_report(
            actuals,
            predictions,
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0
        )
    )

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    cm = save_confusion_matrix(
        actuals,
        predictions,
        CLASS_NAMES
    )

    print("\nConfusion Matrix:")
    print(cm)

    # ========================================================
    # FINAL MESSAGE
    # ========================================================

    print("\n")
    print("=" * 65)
    print("V2 TRAINING COMPLETED")
    print("=" * 65)

    print("\nV2 model:")
    print(MODEL_OUTPUT)

    print("\nV1 model remains untouched:")
    print(r"models\crime_model.pth")

    print("\nV2 evaluation files:")
    print(r"models\confusion_matrix_v2.png")
    print(r"models\training_loss_v2.png")
    print(r"models\training_accuracy_v2.png")

    print("\n")


if __name__ == "__main__":
    main()