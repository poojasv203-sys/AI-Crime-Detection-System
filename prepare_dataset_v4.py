import os
import shutil
import random

# ============================================================
# V4 DATASET PREPARATION
# ============================================================

SOURCE_DIR = r"D:\AI_Crime_Dataset"
OUTPUT_DIR = r"D:\AI_Crime_Training_V4"

RANDOM_SEED = 42

# Train / Validation / Test split
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(RANDOM_SEED)

# ============================================================
# SOURCE CLASSES
# ============================================================

SOURCE_CLASSES = {
    "Normal": [
        "Normal"
    ],

    "Fighting": [
        "Fighting"
    ],

    "Chain_Snatching": [
        "Chain_Snatching_Videos"
    ],

    "Robbery_Burglary": [
        "Robbery",
        "Burglary"
    ],

    "Vandalism": [
        "Vandalism"
    ]
}

# ============================================================
# OUTPUT CLASSES
# ============================================================

OUTPUT_CLASSES = [
    "Normal",
    "Fighting",
    "Chain_Snatching",
    "Robbery_Burglary",
    "Vandalism"
]

SPLITS = [
    "train",
    "val",
    "test"
]

# ============================================================
# CREATE OUTPUT FOLDERS
# ============================================================

print("=" * 65)
print("AI CRIME DETECTION - V4 DATASET PREPARATION")
print("=" * 65)

print("\nCreating V4 dataset folders...")

for split in SPLITS:
    for class_name in OUTPUT_CLASSES:

        folder = os.path.join(
            OUTPUT_DIR,
            split,
            class_name
        )

        os.makedirs(folder, exist_ok=True)

print("Folders created successfully.")

# ============================================================
# COLLECT VIDEOS
# ============================================================

print("\nCollecting videos...")

all_videos = {}

for output_class, source_folders in SOURCE_CLASSES.items():

    videos = []

    for source_folder in source_folders:

        source_path = os.path.join(
            SOURCE_DIR,
            source_folder
        )

        if not os.path.exists(source_path):
            print(
                f"WARNING: Folder not found: {source_path}"
            )
            continue

        for root, dirs, files in os.walk(source_path):

            for filename in files:

                # Supported video extensions
                if filename.lower().endswith(
                    (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".mpeg", ".mpg")
                ):

                    full_path = os.path.join(
                        root,
                        filename
                    )

                    videos.append(full_path)

    all_videos[output_class] = videos

    print(
        f"{output_class:20s}: {len(videos)} videos"
    )

# ============================================================
# CHECK COUNTS
# ============================================================

print("\n" + "=" * 65)
print("SOURCE DATASET SUMMARY")
print("=" * 65)

total_videos = 0

for class_name in OUTPUT_CLASSES:

    count = len(all_videos[class_name])

    total_videos += count

    print(
        f"{class_name:20s}: {count}"
    )

print("-" * 65)
print(
    f"{'TOTAL':20s}: {total_videos}"
)

# ============================================================
# SPLIT VIDEOS
# ============================================================

print("\n" + "=" * 65)
print("SPLITTING VIDEOS")
print("=" * 65)

split_summary = {}

for class_name in OUTPUT_CLASSES:

    videos = all_videos[class_name].copy()

    # Shuffle videos
    random.shuffle(videos)

    total = len(videos)

    train_count = int(total * TRAIN_RATIO)
    val_count = int(total * VAL_RATIO)

    train_videos = videos[:train_count]

    val_videos = videos[
        train_count:
        train_count + val_count
    ]

    test_videos = videos[
        train_count + val_count:
    ]

    split_summary[class_name] = {
        "train": train_videos,
        "val": val_videos,
        "test": test_videos
    }

    print(
        f"\n{class_name}"
    )

    print(
        f"  Train: {len(train_videos)}"
    )

    print(
        f"  Val  : {len(val_videos)}"
    )

    print(
        f"  Test : {len(test_videos)}"
    )

# ============================================================
# COPY VIDEOS
# ============================================================

print("\n" + "=" * 65)
print("COPYING VIDEOS")
print("=" * 65)

for class_name in OUTPUT_CLASSES:

    for split in SPLITS:

        videos = split_summary[class_name][split]

        destination = os.path.join(
            OUTPUT_DIR,
            split,
            class_name
        )

        print(
            f"\nCopying {split} -> {class_name}"
        )

        for index, source_path in enumerate(
            videos,
            start=1
        ):

            filename = os.path.basename(
                source_path
            )

            destination_path = os.path.join(
                destination,
                filename
            )

            # Avoid filename collisions
            if os.path.exists(destination_path):

                base, extension = os.path.splitext(
                    filename
                )

                destination_path = os.path.join(
                    destination,
                    f"{base}_{index}{extension}"
                )

            shutil.copy2(
                source_path,
                destination_path
            )

            print(
                f"  [{index}/{len(videos)}] {filename}"
            )

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 65)
print("V4 DATASET PREPARATION COMPLETE")
print("=" * 65)

print(
    f"\nDataset location:\n{OUTPUT_DIR}"
)

print("\nClasses:")

for class_name in OUTPUT_CLASSES:
    print(
        f"  - {class_name}"
    )

print("\nSplits:")

for split in SPLITS:
    print(
        f"  - {split}"
    )

print("\nFinal counts:")

grand_total = 0

for class_name in OUTPUT_CLASSES:

    train_count = len(
        split_summary[class_name]["train"]
    )

    val_count = len(
        split_summary[class_name]["val"]
    )

    test_count = len(
        split_summary[class_name]["test"]
    )

    class_total = (
        train_count +
        val_count +
        test_count
    )

    grand_total += class_total

    print(
        f"\n{class_name}"
    )

    print(
        f"  Train: {train_count}"
    )

    print(
        f"  Val  : {val_count}"
    )

    print(
        f"  Test : {test_count}"
    )

    print(
        f"  Total: {class_total}"
    )

print("\n" + "-" * 65)

print(
    f"TOTAL VIDEOS: {grand_total}"
)

print("\nShooting was excluded from V4.")

print("\nDone!")