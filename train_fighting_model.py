import os
import copy
import time

import torch
import torch.nn as nn
import torch.optim as optim

from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_DIR = r"D:\CrimeDataset"

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "val")

OUTPUT_PATH = (
    r"C:\Users\ranjitha\Desktop\AI_Crime_Detection"
    r"\models\fighting_model.pth"
)

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 0.0001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# CLASSES
# ============================================================
#
# ONLY TWO CLASSES ARE USED.
#
# Class 0 = Normal
# Class 1 = Fighting
#
# Chain_Snatching is completely ignored.
# ============================================================

CLASS_NAMES = [
    "Normal",
    "Fighting"
]

CLASS_FOLDERS = {
    "Normal": "Normal",
    "Fighting": "Fighting"
}


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("       2-CLASS FIGHTING MODEL TRAINING")
print("=" * 70)

print()
print("Device :", DEVICE)
print("Dataset:", DATASET_DIR)
print("Output :", OUTPUT_PATH)

print()
print("Classes:")
print("0 = Normal")
print("1 = Fighting")

print()
print("IMPORTANT:")
print("Chain Snatching images will NOT be used for this model.")


# ============================================================
# CUSTOM DATASET
# ============================================================

class CrimeDataset(Dataset):

    def __init__(self, root_dir, transform=None):

        self.root_dir = root_dir
        self.transform = transform
        self.samples = []

        valid_extensions = (
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp",
        )

        # ----------------------------------------------------
        # Load ONLY Normal and Fighting
        # ----------------------------------------------------

        for class_index, class_name in enumerate(CLASS_NAMES):

            folder_name = CLASS_FOLDERS[class_name]

            class_dir = os.path.join(
                root_dir,
                folder_name
            )

            if not os.path.exists(class_dir):

                raise FileNotFoundError(
                    f"\nRequired folder not found:\n"
                    f"{class_dir}"
                )

            for filename in os.listdir(class_dir):

                if filename.lower().endswith(
                    valid_extensions
                ):

                    image_path = os.path.join(
                        class_dir,
                        filename
                    )

                    self.samples.append(
                        (
                            image_path,
                            class_index
                        )
                    )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        try:

            image = Image.open(
                image_path
            ).convert("RGB")

        except Exception as exc:

            raise RuntimeError(
                f"Unable to load image:\n"
                f"{image_path}\n\n"
                f"Error: {exc}"
            )

        if self.transform is not None:

            image = self.transform(image)

        return image, label


# ============================================================
# CHECK DATASET
# ============================================================

print()
print("=" * 70)
print("CHECKING DATASET")
print("=" * 70)


for split_name, split_dir in [
    ("TRAIN", TRAIN_DIR),
    ("VAL", VAL_DIR),
]:

    print()
    print(split_name)

    if not os.path.exists(split_dir):

        raise FileNotFoundError(
            f"Dataset directory not found:\n"
            f"{split_dir}"
        )

    normal_dir = os.path.join(
        split_dir,
        "Normal"
    )

    fighting_dir = os.path.join(
        split_dir,
        "Fighting"
    )

    chain_dir = os.path.join(
        split_dir,
        "Chain_Snatching"
    )

    print()

    for class_name, directory in [
        ("Normal", normal_dir),
        ("Fighting", fighting_dir),
        ("Chain_Snatching", chain_dir),
    ]:

        if not os.path.exists(directory):

            if class_name == "Chain_Snatching":

                print(
                    f"{class_name:<20}: "
                    "folder not found"
                )

            else:

                raise FileNotFoundError(
                    f"Required folder not found:\n"
                    f"{directory}"
                )

            continue

        image_count = 0

        for filename in os.listdir(directory):

            if filename.lower().endswith(
                (
                    ".jpg",
                    ".jpeg",
                    ".png",
                    ".bmp",
                    ".webp",
                )
            ):

                image_count += 1

        if class_name == "Chain_Snatching":

            print(
                f"{class_name:<20}: "
                f"{image_count} images "
                "(IGNORED)"
            )

        else:

            print(
                f"{class_name:<20}: "
                f"{image_count} images "
                "(USED)"
            )


# ============================================================
# TRANSFORMS
# ============================================================

train_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.RandomRotation(
        8
    ),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2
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
    ),
])


val_transform = transforms.Compose([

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
    ),
])


# ============================================================
# LOAD DATASET
# ============================================================

print()
print("=" * 70)
print("LOADING DATASET")
print("=" * 70)


train_dataset = CrimeDataset(
    TRAIN_DIR,
    transform=train_transform
)

val_dataset = CrimeDataset(
    VAL_DIR,
    transform=val_transform
)


print()
print("Classes:")
print(CLASS_NAMES)

print()
print("Class mapping:")
print({
    "Normal": 0,
    "Fighting": 1
})

print()
print(
    "Training images :",
    len(train_dataset)
)

print(
    "Validation images:",
    len(val_dataset)
)


# ============================================================
# COUNT CLASSES
# ============================================================

print()
print("=" * 70)
print("CALCULATING CLASS COUNTS")
print("=" * 70)


class_counts = [
    0,
    0
]

for _, class_index in train_dataset.samples:

    class_counts[class_index] += 1


print()

for index, count in enumerate(
    class_counts
):

    print(
        f"{CLASS_NAMES[index]:<20}: "
        f"{count}"
    )


# ============================================================
# CHECK DATASET
# ============================================================

if class_counts[0] == 0:

    raise RuntimeError(
        "No Normal training images found."
    )


if class_counts[1] == 0:

    raise RuntimeError(
        "No Fighting training images found."
    )


# ============================================================
# BALANCED SAMPLER
# ============================================================

print()
print("=" * 70)
print("CREATING BALANCED SAMPLER")
print("=" * 70)


class_weights = []

for count in class_counts:

    if count > 0:

        class_weights.append(
            1.0 / count
        )

    else:

        class_weights.append(0.0)


sample_weights = []

for _, class_index in train_dataset.samples:

    sample_weights.append(
        class_weights[class_index]
    )


sampler = WeightedRandomSampler(

    weights=sample_weights,

    num_samples=len(
        sample_weights
    ),

    replacement=True
)


# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    sampler=sampler,

    num_workers=0
)

val_loader = DataLoader(

    val_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0
)


print()
print(
    "Training batches   :",
    len(train_loader)
)

print(
    "Validation batches :",
    len(val_loader)
)


# ============================================================
# MODEL
# ============================================================

print()
print("=" * 70)
print("CREATING RESNET18 MODEL")
print("=" * 70)


class FightingModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.backbone = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )

        self.backbone.fc = nn.Linear(
            self.backbone.fc.in_features,
            2
        )

    def forward(self, x):

        return self.backbone(x)


model = FightingModel()

model = model.to(DEVICE)


print()
print("Model:")
print("ResNet18")

print()
print("Output classes:")
print("2")


# ============================================================
# LOSS
# ============================================================

criterion = nn.CrossEntropyLoss()


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = optim.AdamW(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=1e-4
)


# ============================================================
# SCHEDULER
# ============================================================

scheduler = optim.lr_scheduler.ReduceLROnPlateau(

    optimizer,

    mode="max",

    factor=0.5,

    patience=2
)


# ============================================================
# TRAINING
# ============================================================

print()
print("=" * 70)
print("STARTING TRAINING")
print("=" * 70)


best_accuracy = 0.0

best_model = copy.deepcopy(
    model.state_dict()
)

start_time = time.time()


for epoch in range(EPOCHS):

    print()
    print("-" * 70)

    print(
        f"Epoch {epoch + 1}/{EPOCHS}"
    )

    print("-" * 70)


    # ========================================================
    # TRAIN
    # ========================================================

    model.train()

    running_loss = 0.0

    correct = 0
    total = 0


    for batch_index, (
        images,
        labels
    ) in enumerate(train_loader):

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
            loss.item()
            * images.size(0)
        )


        _, predicted = torch.max(
            outputs,
            1
        )


        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()


        if (
            batch_index + 1
        ) % 50 == 0:

            progress = (

                (
                    batch_index + 1
                )

                / len(train_loader)

            ) * 100

            print(
                f"Training: "
                f"{progress:6.2f}% | "
                f"Batch "
                f"{batch_index + 1}/"
                f"{len(train_loader)}"
            )


    train_loss = (
        running_loss / total
    )

    train_accuracy = (
        correct / total
    ) * 100


    # ========================================================
    # VALIDATION
    # ========================================================

    model.eval()

    val_loss = 0.0

    val_correct = 0
    val_total = 0


    class_correct = [
        0,
        0
    ]

    class_total = [
        0,
        0
    ]


    with torch.no_grad():

        for images, labels in val_loader:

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


            val_loss += (
                loss.item()
                * images.size(0)
            )


            _, predicted = torch.max(
                outputs,
                1
            )


            val_total += labels.size(0)

            val_correct += (
                predicted == labels
            ).sum().item()


            for label, prediction in zip(
                labels,
                predicted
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


    val_loss = (
        val_loss / val_total
    )

    val_accuracy = (
        val_correct / val_total
    ) * 100


    scheduler.step(
        val_accuracy
    )


    # ========================================================
    # RESULTS
    # ========================================================

    print()

    print(
        f"Train Loss     : "
        f"{train_loss:.4f}"
    )

    print(
        f"Train Accuracy : "
        f"{train_accuracy:.2f}%"
    )

    print(
        f"Val Loss       : "
        f"{val_loss:.4f}"
    )

    print(
        f"Val Accuracy   : "
        f"{val_accuracy:.2f}%"
    )


    print()

    print(
        "Per-class validation accuracy:"
    )


    for index, class_name in enumerate(
        CLASS_NAMES
    ):

        if class_total[index] > 0:

            accuracy = (

                class_correct[index]
                / class_total[index]

            ) * 100

        else:

            accuracy = 0.0


        print(
            f"{class_name:<20}: "
            f"{accuracy:.2f}% "
            f"("
            f"{class_correct[index]}"
            f"/"
            f"{class_total[index]}"
            f")"
        )


    # ========================================================
    # SAVE BEST MODEL
    # ========================================================

    if val_accuracy > best_accuracy:

        best_accuracy = (
            val_accuracy
        )

        best_model = copy.deepcopy(
            model.state_dict()
        )

        print()

        print(
            f"*** NEW BEST MODEL: "
            f"{best_accuracy:.2f}% ***"
        )


# ============================================================
# LOAD BEST MODEL
# ============================================================

model.load_state_dict(
    best_model
)


# ============================================================
# SAVE MODEL
# ============================================================

print()
print("=" * 70)
print("SAVING BEST MODEL")
print("=" * 70)


os.makedirs(
    os.path.dirname(
        OUTPUT_PATH
    ),
    exist_ok=True
)


checkpoint = {

    "model_state_dict":
        model.state_dict(),

    "classes":
        CLASS_NAMES,

    "class_to_idx":
    {
        "Normal": 0,
        "Fighting": 1
    },

    "image_size":
        IMAGE_SIZE,

    "best_val_accuracy":
        best_accuracy
}


torch.save(
    checkpoint,
    OUTPUT_PATH
)


# ============================================================
# TRAINING TIME
# ============================================================

elapsed = (
    time.time()
    - start_time
)


# ============================================================
# FINAL RESULT
# ============================================================

print()
print("=" * 70)
print("TRAINING COMPLETED")
print("=" * 70)

print()

print(
    f"Best validation accuracy: "
    f"{best_accuracy:.2f}%"
)

print(
    f"Training time: "
    f"{elapsed / 60:.2f} minutes"
)

print()

print("Model saved to:")

print(
    OUTPUT_PATH
)

print()

print("Classes:")

for index, class_name in enumerate(
    CLASS_NAMES
):

    print(
        f"{index} = {class_name}"
    )

print()

print("=" * 70)
print("CHAIN SNATCHING CLASS WAS NOT USED")
print("=" * 70)