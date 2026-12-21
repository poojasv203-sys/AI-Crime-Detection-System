import os
import random
import copy
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import cv2


# ============================================================
# CONFIGURATION
# ============================================================

# RWF-2000 Normal videos
NORMAL_TRAIN_DIR = r"D:\RWF\RWF-2000\train\NonFight"
NORMAL_VAL_DIR   = r"D:\RWF\RWF-2000\val\NonFight"

# ============================================================
# IMPORTANT:
# CHANGE THESE TWO PATHS TO YOUR ACTUAL CHAIN SNATCHING
# TRAINING AND VALIDATION FOLDERS.
# ============================================================

CHAIN_TRAIN_DIR = r"D:\CrimeDataset\train\Chain_Snatching"
CHAIN_VAL_DIR   = r"D:\CrimeDataset\val\Chain_Snatching"


# Model output
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "chain_snatching_model.pth"

# Training settings
NUM_FRAMES = 4
IMAGE_SIZE = 160
BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 0.0001

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# VIDEO EXTENSIONS
# ============================================================

VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm",
    ".mpeg",
    ".mpg",
}


# ============================================================
# FIND VIDEOS
# ============================================================

def get_videos(folder):

    folder = Path(folder)

    if not folder.exists():
        return []

    videos = []

    for file in folder.rglob("*"):
        if file.is_file() and file.suffix.lower() in VIDEO_EXTENSIONS:
            videos.append(str(file))

    return sorted(videos)


# ============================================================
# READ VIDEO FRAMES
# ============================================================

def load_video_frames(video_path, num_frames=NUM_FRAMES):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return []

    # Select evenly spaced frames
    frame_indexes = [
        int(i * (total_frames - 1) / max(num_frames - 1, 1))
        for i in range(num_frames)
    ]

    frames = []

    for frame_index in frame_indexes:

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

        success, frame = cap.read()

        if not success:
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = Image.fromarray(frame)

        frames.append(image)

    cap.release()

    return frames


# ============================================================
# DATASET
# ============================================================

class CrimeDataset(Dataset):

    def __init__(self, samples, transform=None):

        self.samples = samples
        self.transform = transform

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        video_path, label = self.samples[index]

        frames = load_video_frames(video_path)

        # If video cannot be read, try another frame strategy
        if len(frames) == 0:

            blank = Image.new(
                "RGB",
                (IMAGE_SIZE, IMAGE_SIZE),
                (0, 0, 0)
            )

            frames = [blank] * NUM_FRAMES

        # Make sure we have exactly NUM_FRAMES
        while len(frames) < NUM_FRAMES:

            frames.append(frames[-1].copy())

        frames = frames[:NUM_FRAMES]

        processed_frames = []

        for frame in frames:

            if self.transform:
                frame = self.transform(frame)

            processed_frames.append(frame)

        # Shape:
        # [NUM_FRAMES, 3, H, W]

        video_tensor = torch.stack(processed_frames)

        return video_tensor, torch.tensor(label, dtype=torch.long)


# ============================================================
# TRANSFORMS
# ============================================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.15
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# ============================================================
# RESNET18 MODEL
# ============================================================

class VideoResNet18(nn.Module):

    def __init__(self, num_classes=2):

        super().__init__()

        print("Loading ResNet18...")

        weights = models.ResNet18_Weights.DEFAULT

        self.backbone = models.resnet18(weights=weights)

        in_features = self.backbone.fc.in_features

        self.backbone.fc = nn.Linear(
            in_features,
            num_classes
        )

    def forward(self, x):

        # x:
        # [batch, frames, channels, height, width]

        batch_size, frames, channels, height, width = x.shape

        x = x.view(
            batch_size * frames,
            channels,
            height,
            width
        )

        features = self.backbone(x)

        features = features.view(
            batch_size,
            frames,
            -1
        )

        # Average frame predictions
        output = features.mean(dim=1)

        return output


# ============================================================
# DATASET CHECK
# ============================================================

def check_dataset():

    print()
    print("=" * 70)
    print("CHAIN SNATCHING / NORMAL MODEL TRAINING")
    print("=" * 70)

    print()
    print("Device:", DEVICE)

    print()
    print("Checking dataset...")

    chain_train = get_videos(CHAIN_TRAIN_DIR)
    normal_train = get_videos(NORMAL_TRAIN_DIR)

    chain_val = get_videos(CHAIN_VAL_DIR)
    normal_val = get_videos(NORMAL_VAL_DIR)

    print()
    print("Original training data:")
    print("Chain Snatching :", len(chain_train))
    print("Normal          :", len(normal_train))

    print()
    print("Original validation data:")
    print("Chain Snatching :", len(chain_val))
    print("Normal          :", len(normal_val))

    if len(chain_train) == 0:

        print()
        print("ERROR: No Chain Snatching training videos found.")
        print()
        print("Current path:")
        print(CHAIN_TRAIN_DIR)

        return None

    if len(chain_val) == 0:

        print()
        print("ERROR: No Chain Snatching validation videos found.")
        print()
        print("Current path:")
        print(CHAIN_VAL_DIR)

        return None

    if len(normal_train) == 0:

        print()
        print("ERROR: No Normal training videos found.")
        print(NORMAL_TRAIN_DIR)

        return None

    if len(normal_val) == 0:

        print()
        print("ERROR: No Normal validation videos found.")
        print(NORMAL_VAL_DIR)

        return None

    # --------------------------------------------------------
    # BALANCE TRAINING DATA
    # --------------------------------------------------------

    train_count = min(
        len(chain_train),
        len(normal_train)
    )

    random.shuffle(chain_train)
    random.shuffle(normal_train)

    chain_train = chain_train[:train_count]
    normal_train = normal_train[:train_count]

    # --------------------------------------------------------
    # BALANCE VALIDATION DATA
    # --------------------------------------------------------

    val_count = min(
        len(chain_val),
        len(normal_val)
    )

    random.shuffle(chain_val)
    random.shuffle(normal_val)

    chain_val = chain_val[:val_count]
    normal_val = normal_val[:val_count]

    print()
    print("Balanced training dataset:")
    print("Chain Snatching :", len(chain_train))
    print("Normal          :", len(normal_train))
    print("Total           :", len(chain_train) + len(normal_train))

    print()
    print("Balanced validation dataset:")
    print("Chain Snatching :", len(chain_val))
    print("Normal          :", len(normal_val))
    print("Total           :", len(chain_val) + len(normal_val))

    # --------------------------------------------------------
    # CREATE SAMPLES
    # --------------------------------------------------------

    train_samples = []

    # Class 0 = Normal
    for video in normal_train:
        train_samples.append((video, 0))

    # Class 1 = Chain Snatching
    for video in chain_train:
        train_samples.append((video, 1))

    val_samples = []

    # Class 0 = Normal
    for video in normal_val:
        val_samples.append((video, 0))

    # Class 1 = Chain Snatching
    for video in chain_val:
        val_samples.append((video, 1))

    random.shuffle(train_samples)
    random.shuffle(val_samples)

    return train_samples, val_samples


# ============================================================
# VALIDATION
# ============================================================

def validate(model, loader):

    model.eval()

    total = 0
    correct = 0

    class_correct = [0, 0]
    class_total = [0, 0]

    with torch.no_grad():

        for videos, labels in loader:

            videos = videos.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(videos)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            total += labels.size(0)

            correct += (
                predictions == labels
            ).sum().item()

            for label, prediction in zip(
                labels,
                predictions
            ):

                label_value = label.item()
                prediction_value = prediction.item()

                class_total[label_value] += 1

                if label_value == prediction_value:
                    class_correct[label_value] += 1

    overall_accuracy = (
        correct / total
        if total > 0
        else 0
    )

    class_accuracy = []

    for i in range(2):

        if class_total[i] > 0:

            accuracy = (
                class_correct[i]
                / class_total[i]
            )

        else:

            accuracy = 0

        class_accuracy.append(accuracy)

    return overall_accuracy, class_accuracy


# ============================================================
# TRAINING
# ============================================================

def train():

    result = check_dataset()

    if result is None:
        return

    train_samples, val_samples = result

    print()
    print("Training videos:", len(train_samples))
    print("Validation videos:", len(val_samples))

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    train_dataset = CrimeDataset(
        train_samples,
        transform=train_transform
    )

    val_dataset = CrimeDataset(
        val_samples,
        transform=val_transform
    )

    # --------------------------------------------------------
    # DATALOADERS
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = VideoResNet18(
        num_classes=2
    )

    model = model.to(DEVICE)

    # --------------------------------------------------------
    # LOSS
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    best_accuracy = 0.0
    best_model = None

    for epoch in range(EPOCHS):

        print()
        print("=" * 70)
        print(
            f"Epoch {epoch + 1}/{EPOCHS}"
        )
        print("=" * 70)

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for batch_index, (videos, labels) in enumerate(
            train_loader
        ):

            videos = videos.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(videos)

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

            if (
                (batch_index + 1) % 10 == 0
                or
                (batch_index + 1) == len(train_loader)
            ):

                print(
                    f"Batch {batch_index + 1}/"
                    f"{len(train_loader)} "
                    f"Loss: {loss.item():.4f}"
                )

        # ----------------------------------------------------
        # TRAINING METRICS
        # ----------------------------------------------------

        train_loss = (
            running_loss / len(train_loader)
        )

        train_accuracy = (
            correct / total
            if total > 0
            else 0
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        val_accuracy, class_accuracy = validate(
            model,
            val_loader
        )

        print()
        print("Class validation accuracy:")

        print(
            f"Normal          : "
            f"{class_accuracy[0] * 100:.2f}%"
        )

        print(
            f"Chain Snatching : "
            f"{class_accuracy[1] * 100:.2f}%"
        )

        print()
        print(
            f"Training Loss: "
            f"{train_loss:.4f}"
        )

        print(
            f"Training Accuracy: "
            f"{train_accuracy * 100:.2f}%"
        )

        print(
            f"Validation Accuracy: "
            f"{val_accuracy * 100:.2f}%"
        )

        # ----------------------------------------------------
        # SAVE BEST MODEL
        # ----------------------------------------------------

        if val_accuracy > best_accuracy:

            best_accuracy = val_accuracy

            best_model = copy.deepcopy(
                model.state_dict()
            )

            MODEL_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            torch.save(
                {
                    "model_state_dict": best_model,
                    "classes": {
                        0: "Normal",
                        1: "Chain_Snatching"
                    },
                    "num_frames": NUM_FRAMES,
                    "image_size": IMAGE_SIZE,
                    "validation_accuracy": best_accuracy
                },
                MODEL_PATH
            )

            print()
            print("Best model saved:")
            print(MODEL_PATH)

    # --------------------------------------------------------
    # COMPLETED
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("CHAIN SNATCHING MODEL TRAINING COMPLETED")
    print("=" * 70)

    print()
    print(
        f"Best validation accuracy: "
        f"{best_accuracy * 100:.2f}%"
    )

    print()
    print("Model:")
    print(MODEL_PATH)

    print()
    print("Classes:")
    print("0 = Normal")
    print("1 = Chain Snatching")

    print()
    print("=" * 70)


# ============================================================
# PROGRAM ENTRY
# ============================================================

if __name__ == "__main__":
    train()