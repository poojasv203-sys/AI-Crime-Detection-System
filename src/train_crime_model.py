import os
import sys
import cv2
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


# ============================================================
# PATHS
# ============================================================

RWF_TRAIN_FIGHT = r"D:\RWF\RWF-2000\train\Fight"
RWF_TRAIN_NORMAL = r"D:\RWF\RWF-2000\train\NonFight"

RWF_VAL_FIGHT = r"D:\RWF\RWF-2000\val\Fight"
RWF_VAL_NORMAL = r"D:\RWF\RWF-2000\val\NonFight"

CHAIN_TRAIN = r"D:\CrimeDataset\train\Chain_Snatching"
CHAIN_VAL = r"D:\CrimeDataset\val\Chain_Snatching"

MODEL_DIR = r"C:\Users\ranjitha\Desktop\AI_Crime_Detection\models"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "crime_classifier.pth"
)


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = 224

FRAMES_PER_VIDEO = 8

BATCH_SIZE = 2

EPOCHS = 5

LEARNING_RATE = 0.0001


CLASS_NAMES = [
    "Fighting",
    "Normal",
    "Chain_Snatching"
]

NUM_CLASSES = len(CLASS_NAMES)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# VIDEO EXTENSIONS
# ============================================================

VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv"
}


# ============================================================
# COUNT VIDEOS
# ============================================================

def count_videos(folder):

    if not os.path.exists(folder):

        return 0

    count = 0

    for filename in os.listdir(folder):

        extension = os.path.splitext(
            filename
        )[1].lower()

        if extension in VIDEO_EXTENSIONS:

            count += 1

    return count


# ============================================================
# PRINT DATASET INFORMATION
# ============================================================

def check_dataset():

    print()
    print("=" * 60)
    print("             DATASET CHECK")
    print("=" * 60)

    print()
    print("TRAIN DATA")
    print("-" * 60)

    train_fighting = count_videos(
        RWF_TRAIN_FIGHT
    )

    train_normal = count_videos(
        RWF_TRAIN_NORMAL
    )

    train_chain = count_videos(
        CHAIN_TRAIN
    )

    print(
        f"Fighting        : {train_fighting}"
    )

    print(
        f"Normal          : {train_normal}"
    )

    print(
        f"Chain_Snatching : {train_chain}"
    )

    print()
    print("VALIDATION DATA")
    print("-" * 60)

    val_fighting = count_videos(
        RWF_VAL_FIGHT
    )

    val_normal = count_videos(
        RWF_VAL_NORMAL
    )

    val_chain = count_videos(
        CHAIN_VAL
    )

    print(
        f"Fighting        : {val_fighting}"
    )

    print(
        f"Normal          : {val_normal}"
    )

    print(
        f"Chain_Snatching : {val_chain}"
    )

    print()
    print("=" * 60)

    total_train = (
        train_fighting
        + train_normal
        + train_chain
    )

    total_val = (
        val_fighting
        + val_normal
        + val_chain
    )

    print(
        f"Total training videos   : {total_train}"
    )

    print(
        f"Total validation videos : {total_val}"
    )

    print("=" * 60)

    # --------------------------------------------------------
    # Check expected dataset
    # --------------------------------------------------------

    expected_train = {
        "Fighting": 800,
        "Normal": 800,
        "Chain_Snatching": 136
    }

    expected_val = {
        "Fighting": 200,
        "Normal": 200,
        "Chain_Snatching": 34
    }

    print()
    print("EXPECTED")
    print("-" * 60)

    print(
        "Train  → Fighting 800 | Normal 800 | Chain Snatching 136"
    )

    print(
        "Val    → Fighting 200 | Normal 200 | Chain Snatching 34"
    )

    print()

    actual_train = {
        "Fighting": train_fighting,
        "Normal": train_normal,
        "Chain_Snatching": train_chain
    }

    actual_val = {
        "Fighting": val_fighting,
        "Normal": val_normal,
        "Chain_Snatching": val_chain
    }

    if actual_train == expected_train:

        print(
            "TRAIN DATASET: OK"
        )

    else:

        print(
            "WARNING: TRAIN DATASET COUNTS DIFFER"
        )

    if actual_val == expected_val:

        print(
            "VALIDATION DATASET: OK"
        )

    else:

        print(
            "WARNING: VALIDATION DATASET COUNTS DIFFER"
        )

    print()


# ============================================================
# BUILD SAMPLE LIST
# ============================================================

def build_samples():

    train_samples = []

    val_samples = []

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    sources_train = [

        (
            RWF_TRAIN_FIGHT,
            0
        ),

        (
            RWF_TRAIN_NORMAL,
            1
        ),

        (
            CHAIN_TRAIN,
            2
        )
    ]

    for folder, label in sources_train:

        if not os.path.exists(folder):

            print(
                "WARNING: Folder not found:",
                folder
            )

            continue

        for filename in os.listdir(folder):

            extension = os.path.splitext(
                filename
            )[1].lower()

            if extension not in VIDEO_EXTENSIONS:

                continue

            video_path = os.path.join(
                folder,
                filename
            )

            train_samples.append(
                (
                    video_path,
                    label
                )
            )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    sources_val = [

        (
            RWF_VAL_FIGHT,
            0
        ),

        (
            RWF_VAL_NORMAL,
            1
        ),

        (
            CHAIN_VAL,
            2
        )
    ]

    for folder, label in sources_val:

        if not os.path.exists(folder):

            print(
                "WARNING: Folder not found:",
                folder
            )

            continue

        for filename in os.listdir(folder):

            extension = os.path.splitext(
                filename
            )[1].lower()

            if extension not in VIDEO_EXTENSIONS:

                continue

            video_path = os.path.join(
                folder,
                filename
            )

            val_samples.append(
                (
                    video_path,
                    label
                )
            )

    return train_samples, val_samples


# ============================================================
# TRANSFORMS
# ============================================================

train_transform = transforms.Compose([

    transforms.ToPILImage(),

    transforms.Resize(
        (
            IMAGE_SIZE,
            IMAGE_SIZE
        )
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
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


val_transform = transforms.Compose([

    transforms.ToPILImage(),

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
# VIDEO DATASET
# ============================================================

class CrimeVideoDataset(Dataset):

    def __init__(
        self,
        samples,
        transform
    ):

        self.samples = samples

        self.transform = transform

    def __len__(self):

        return len(
            self.samples
        )

    def read_frames(
        self,
        video_path
    ):

        cap = cv2.VideoCapture(
            video_path
        )

        if not cap.isOpened():

            return None

        total_frames = int(
            cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        if total_frames <= 0:

            cap.release()

            return None

        # ----------------------------------------------------
        # Select evenly spaced frames
        # ----------------------------------------------------

        indices = torch.linspace(
            0,
            total_frames - 1,
            FRAMES_PER_VIDEO
        ).long().tolist()

        frames = []

        for index in indices:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                index
            )

            ret, frame = cap.read()

            if not ret:

                continue

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frame = self.transform(
                frame
            )

            frames.append(
                frame
            )

        cap.release()

        if len(frames) == 0:

            return None

        # ----------------------------------------------------
        # Fill missing frames
        # ----------------------------------------------------

        while len(frames) < FRAMES_PER_VIDEO:

            frames.append(
                frames[-1].clone()
            )

        return torch.stack(
            frames[
                :FRAMES_PER_VIDEO
            ]
        )

    def __getitem__(
        self,
        index
    ):

        video_path, label = (
            self.samples[index]
        )

        frames = self.read_frames(
            video_path
        )

        # ----------------------------------------------------
        # Fallback if a video cannot be read
        # ----------------------------------------------------

        if frames is None:

            frames = torch.zeros(
                FRAMES_PER_VIDEO,
                3,
                IMAGE_SIZE,
                IMAGE_SIZE
            )

        return (
            frames,
            torch.tensor(
                label,
                dtype=torch.long
            )
        )


# ============================================================
# CREATE MODEL
# ============================================================

def create_model():

    print()
    print(
        "Loading ResNet-18..."
    )

    weights = (
        models.ResNet18_Weights.DEFAULT
    )

    model = models.resnet18(
        weights=weights
    )

    # Freeze feature extractor

    for parameter in model.parameters():

        parameter.requires_grad = False

    # Replace final layer

    input_features = (
        model.fc.in_features
    )

    model.fc = nn.Linear(
        input_features,
        NUM_CLASSES
    )

    model = model.to(
        DEVICE
    )

    return model


# ============================================================
# MAIN TRAINING
# ============================================================

def train_model():

    print()
    print("=" * 60)
    print("          AI CRIME MODEL TRAINING")
    print("=" * 60)

    print(
        "Device:",
        DEVICE
    )

    print("=" * 60)

    # --------------------------------------------------------
    # Build samples
    # --------------------------------------------------------

    train_samples, val_samples = (
        build_samples()
    )

    print()
    print(
        "Training samples:",
        len(train_samples)
    )

    print(
        "Validation samples:",
        len(val_samples)
    )

    # --------------------------------------------------------
    # Count classes
    # --------------------------------------------------------

    train_counts = [
        0,
        0,
        0
    ]

    val_counts = [
        0,
        0,
        0
    ]

    for _, label in train_samples:

        train_counts[label] += 1

    for _, label in val_samples:

        val_counts[label] += 1

    print()
    print("TRAIN CLASS COUNTS")
    print("-" * 40)

    for index, name in enumerate(
        CLASS_NAMES
    ):

        print(
            f"{name}: "
            f"{train_counts[index]}"
        )

    print()
    print("VALIDATION CLASS COUNTS")
    print("-" * 40)

    for index, name in enumerate(
        CLASS_NAMES
    ):

        print(
            f"{name}: "
            f"{val_counts[index]}"
        )

    # --------------------------------------------------------
    # Safety check
    # --------------------------------------------------------

    if len(train_samples) == 0:

        raise RuntimeError(
            "No training videos found."
        )

    if len(val_samples) == 0:

        raise RuntimeError(
            "No validation videos found."
        )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    train_dataset = CrimeVideoDataset(
        train_samples,
        train_transform
    )

    val_dataset = CrimeVideoDataset(
        val_samples,
        val_transform
    )

    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = create_model()

    # --------------------------------------------------------
    # Class weights
    #
    # Helps because:
    #
    # Fighting        = 800
    # Normal          = 800
    # Chain Snatching = 136
    # --------------------------------------------------------

    total = sum(
        train_counts
    )

    class_weights = []

    for count in train_counts:

        if count == 0:

            class_weights.append(
                0.0
            )

        else:

            class_weights.append(
                total /
                (
                    NUM_CLASSES
                    * count
                )
            )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32
    ).to(
        DEVICE
    )

    print()
    print(
        "Class weights:",
        class_weights.cpu().numpy()
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.Adam(
        model.fc.parameters(),
        lr=LEARNING_RATE
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    best_accuracy = 0.0

    for epoch in range(EPOCHS):

        print()
        print("=" * 60)

        print(
            f"Epoch "
            f"{epoch + 1}/{EPOCHS}"
        )

        print("=" * 60)

        model.train()

        total_loss = 0.0

        correct = 0

        total_items = 0

        for batch_index, (
            videos,
            labels
        ) in enumerate(train_loader):

            batch_size = (
                videos.shape[0]
            )

            # B x T x C x H x W
            # →
            # B*T x C x H x W

            frames = videos.reshape(
                -1,
                3,
                IMAGE_SIZE,
                IMAGE_SIZE
            )

            frames = frames.to(
                DEVICE
            )

            labels = labels.to(
                DEVICE
            )

            # ------------------------------------------------
            # Extract frame predictions
            # ------------------------------------------------

            frame_output = model(
                frames
            )

            # ------------------------------------------------
            # B*T x Classes
            # →
            # B x T x Classes
            # ------------------------------------------------

            frame_output = frame_output.reshape(
                batch_size,
                FRAMES_PER_VIDEO,
                NUM_CLASSES
            )

            # ------------------------------------------------
            # Temporal average
            # ------------------------------------------------

            output = frame_output.mean(
                dim=1
            )

            loss = criterion(
                output,
                labels
            )

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            total_loss += (
                loss.item()
            )

            predictions = (
                output.argmax(
                    dim=1
                )
            )

            correct += (
                predictions == labels
            ).sum().item()

            total_items += (
                labels.size(0)
            )

            if (
                batch_index + 1
            ) % 20 == 0:

                print(
                    f"Batch "
                    f"{batch_index + 1}/"
                    f"{len(train_loader)} "
                    f"Loss: "
                    f"{loss.item():.4f}"
                )

        train_accuracy = (
            correct / total_items
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        model.eval()

        val_correct = 0

        val_total = 0

        class_correct = [
            0,
            0,
            0
        ]

        class_total = [
            0,
            0,
            0
        ]

        with torch.no_grad():

            for videos, labels in val_loader:

                batch_size = (
                    videos.shape[0]
                )

                frames = videos.reshape(
                    -1,
                    3,
                    IMAGE_SIZE,
                    IMAGE_SIZE
                )

                frames = frames.to(
                    DEVICE
                )

                labels = labels.to(
                    DEVICE
                )

                frame_output = model(
                    frames
                )

                frame_output = frame_output.reshape(
                    batch_size,
                    FRAMES_PER_VIDEO,
                    NUM_CLASSES
                )

                output = frame_output.mean(
                    dim=1
                )

                predictions = (
                    output.argmax(
                        dim=1
                    )
                )

                val_correct += (
                    predictions == labels
                ).sum().item()

                val_total += (
                    labels.size(0)
                )

                for label, prediction in zip(
                    labels,
                    predictions
                ):

                    label_index = (
                        label.item()
                    )

                    class_total[
                        label_index
                    ] += 1

                    if label == prediction:

                        class_correct[
                            label_index
                        ] += 1

        val_accuracy = (
            val_correct / val_total
        )

        print()
        print(
            "Class validation accuracy:"
        )

        for index, name in enumerate(
            CLASS_NAMES
        ):

            if class_total[index] > 0:

                accuracy = (
                    class_correct[index]
                    /
                    class_total[index]
                )

            else:

                accuracy = 0.0

            print(
                f"{name}: "
                f"{accuracy * 100:.2f}%"
            )

        print()
        print(
            f"Training Loss: "
            f"{total_loss / len(train_loader):.4f}"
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
        # Save best model
        # ----------------------------------------------------

        if val_accuracy > best_accuracy:

            best_accuracy = val_accuracy

            os.makedirs(
                MODEL_DIR,
                exist_ok=True
            )

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "class_names":
                        CLASS_NAMES,

                    "best_accuracy":
                        best_accuracy
                },
                MODEL_PATH
            )

            print()
            print(
                "Best model saved:"
            )

            print(
                MODEL_PATH
            )

    print()
    print("=" * 60)
    print("          TRAINING COMPLETED")
    print("=" * 60)

    print(
        "Best validation accuracy:",
        f"{best_accuracy * 100:.2f}%"
    )

    print(
        "Model:",
        MODEL_PATH
    )


# ============================================================
# PROGRAM ENTRY
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # CHECK MODE
    # --------------------------------------------------------

    if (
        len(sys.argv) > 1
        and sys.argv[1].lower() == "--check"
    ):

        check_dataset()

    # --------------------------------------------------------
    # TRAIN MODE
    # --------------------------------------------------------

    else:

        train_model()