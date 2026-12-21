import os

dataset_path = r"D:\AI_Crime_Dataset"

video_extensions = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v")

folders = [
    "Fighting",
    "Chain_Snatching_Videos",
    "Robbery",
    "Burglary",
    "Shooting",
    "Vandalism",
    "Normal"
]

print("\nVIDEO COUNT")
print("-" * 40)

total = 0

for folder in folders:
    folder_path = os.path.join(dataset_path, folder)

    count = 0

    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(video_extensions):
                count += 1

    print(f"{folder:<25}: {count}")
    total += count

print("-" * 40)
print(f"{'TOTAL':<25}: {total}")