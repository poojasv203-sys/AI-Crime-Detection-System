import os
import random
import shutil
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

SOURCE_DIR = Path(r"D:\AI_Crime_Dataset")
OUTPUT_DIR = Path(r"D:\AI_Crime_Training")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42

VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".wmv",
    ".m4v"
}

# ============================================================
# FINAL CLASSES
# ============================================================

CLASS_MAPPING = {
    "Normal": ["Normal"],
    "Fighting": ["Fighting"],
    "Chain_Snatching": ["Chain_Snatching_Videos"],
    "Robbery_Burglary": ["Robbery", "Burglary"],
    "Shooting": ["Shooting"],
    "Vandalism": ["Vandalism"]
}

# ============================================================
# CHECK SOURCE DATASET
# ============================================================

if not SOURCE_DIR.exists():
    print("ERROR: Source dataset not found!")
    print(f"Expected location: {SOURCE_DIR}")
    exit()

print("=" * 60)
print("AI CRIME DETECTION - DATASET PREPARATION")
print("=" * 60)

print(f"\nSource dataset:")
print(SOURCE_DIR)

print(f"\nOutput dataset:")
print(OUTPUT_DIR)

# ============================================================
# PREVENT ACCIDENTAL MIXING
# ============================================================

if OUTPUT_DIR.exists():
    existing_files = list(OUTPUT_DIR.rglob("*"))

    if existing_files:
        print("\nERROR: Output folder already contains files.")
        print(f"Output folder: {OUTPUT_DIR}")
        print("\nTo avoid mixing old and new train/validation/test data,")
        print("please delete or rename the existing D:\\AI_Crime_Training folder")
        print("and run this script again.")
        exit()

# ============================================================
# CREATE TRAIN / VAL / TEST FOLDERS
# ============================================================

splits = ["train", "val", "test"]

for split in splits:
    for class_name in CLASS_MAPPING:
        folder = OUTPUT_DIR / split / class_name
        folder.mkdir(parents=True, exist_ok=True)

print("\nCreated training structure.")

# ============================================================
# RANDOM SEED
# ============================================================

random.seed(RANDOM_SEED)

# ============================================================
# FUNCTION TO GET VIDEOS
# ============================================================

def get_videos(folder):
    """
    Return all supported video files inside a folder.
    """

    if not folder.exists():
        print(f"WARNING: Folder not found: {folder}")
        return []

    videos = []

    for file in folder.iterdir():
        if file.is_file() and file.suffix.lower() in VIDEO_EXTENSIONS:
            videos.append(file)

    return videos


# ============================================================
# SPLIT FUNCTION
# ============================================================

def split_videos(videos):

    videos = videos.copy()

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

    return train_videos, val_videos, test_videos


# ============================================================
# COPY VIDEOS
# ============================================================

def copy_videos(videos, destination, source_folder):

    copied = 0

    for video in videos:

        # Add source folder to filename when necessary.
        # This prevents collisions between Robbery and Burglary.
        new_name = f"{source_folder}_{video.name}"

        destination_file = destination / new_name

        shutil.copy2(video, destination_file)

        copied += 1

    return copied


# ============================================================
# PROCESS EACH FINAL CLASS
# ============================================================

overall_counts = {
    "train": {},
    "val": {},
    "test": {}
}

print("\n")
print("=" * 60)
print("PROCESSING DATASET")
print("=" * 60)

for final_class, source_folders in CLASS_MAPPING.items():

    print(f"\nProcessing: {final_class}")

    # --------------------------------------------------------
    # Collect videos from all source folders
    # --------------------------------------------------------

    all_videos = []

    for source_folder in source_folders:

        folder_path = SOURCE_DIR / source_folder

        videos = get_videos(folder_path)

        print(
            f"  {source_folder:<25} : {len(videos)} videos"
        )

        # Store source folder together with video path
        for video in videos:
            all_videos.append(
                (video, source_folder)
            )

    # --------------------------------------------------------
    # Shuffle entire final class
    # --------------------------------------------------------

    random.shuffle(all_videos)

    total = len(all_videos)

    # --------------------------------------------------------
    # Calculate split
    # --------------------------------------------------------

    train_count = int(total * TRAIN_RATIO)
    val_count = int(total * VAL_RATIO)

    train_data = all_videos[:train_count]

    val_data = all_videos[
        train_count:
        train_count + val_count
    ]

    test_data = all_videos[
        train_count + val_count:
    ]

    # --------------------------------------------------------
    # Copy TRAIN
    # --------------------------------------------------------

    train_destination = (
        OUTPUT_DIR /
        "train" /
        final_class
    )

    train_copied = 0

    for video, source_folder in train_data:

        new_name = f"{source_folder}_{video.name}"

        shutil.copy2(
            video,
            train_destination / new_name
        )

        train_copied += 1

    # --------------------------------------------------------
    # Copy VALIDATION
    # --------------------------------------------------------

    val_destination = (
        OUTPUT_DIR /
        "val" /
        final_class
    )

    val_copied = 0

    for video, source_folder in val_data:

        new_name = f"{source_folder}_{video.name}"

        shutil.copy2(
            video,
            val_destination / new_name
        )

        val_copied += 1

    # --------------------------------------------------------
    # Copy TEST
    # --------------------------------------------------------

    test_destination = (
        OUTPUT_DIR /
        "test" /
        final_class
    )

    test_copied = 0

    for video, source_folder in test_data:

        new_name = f"{source_folder}_{video.name}"

        shutil.copy2(
            video,
            test_destination / new_name
        )

        test_copied += 1

    # --------------------------------------------------------
    # Save counts
    # --------------------------------------------------------

    overall_counts["train"][final_class] = train_copied
    overall_counts["val"][final_class] = val_copied
    overall_counts["test"][final_class] = test_copied

    print(
        f"  Total : {total}"
    )

    print(
        f"  Train : {train_copied}"
    )

    print(
        f"  Val   : {val_copied}"
    )

    print(
        f"  Test  : {test_copied}"
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 60)
print("FINAL DATASET SUMMARY")
print("=" * 60)

print(
    f"\n{'Class':<22}"
    f"{'Train':>10}"
    f"{'Val':>10}"
    f"{'Test':>10}"
    f"{'Total':>10}"
)

print("-" * 62)

grand_train = 0
grand_val = 0
grand_test = 0

for class_name in CLASS_MAPPING:

    train_count = overall_counts["train"][class_name]
    val_count = overall_counts["val"][class_name]
    test_count = overall_counts["test"][class_name]

    total = (
        train_count +
        val_count +
        test_count
    )

    grand_train += train_count
    grand_val += val_count
    grand_test += test_count

    print(
        f"{class_name:<22}"
        f"{train_count:>10}"
        f"{val_count:>10}"
        f"{test_count:>10}"
        f"{total:>10}"
    )

print("-" * 62)

grand_total = (
    grand_train +
    grand_val +
    grand_test
)

print(
    f"{'TOTAL':<22}"
    f"{grand_train:>10}"
    f"{grand_val:>10}"
    f"{grand_test:>10}"
    f"{grand_total:>10}"
)

print("\n")
print("=" * 60)
print("DATASET PREPARATION COMPLETED")
print("=" * 60)

print(f"\nTraining dataset created at:")

print(OUTPUT_DIR)

print("\nFinal classes:")

for class_name in CLASS_MAPPING:
    print(f"  - {class_name}")

print("\nYour original dataset was NOT modified.")
print("Robbery and Burglary were combined only in the training dataset.")