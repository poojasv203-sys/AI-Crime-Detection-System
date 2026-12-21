import cv2
import os

input_file = r"C:\Users\ranjitha\Desktop\AI_Crime_Detection\input\normal.mp4"
output_file = r"C:\Users\ranjitha\Desktop\AI_Crime_Detection\input\normal_fixed.mp4"

cap = cv2.VideoCapture(input_file)

if not cap.isOpened():
    print("ERROR: Could not open normal.mp4")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("Input:")
print("FPS:", fps)
print("Width:", width)
print("Height:", height)

# Try browser-friendly MP4 codec
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    output_file,
    fourcc,
    fps,
    (width, height)
)

if not out.isOpened():
    print("ERROR: Could not create output video")
    cap.release()
    exit()

frame_count = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    out.write(frame)

    frame_count += 1

cap.release()
out.release()

print()
print("Conversion completed.")
print("Frames:", frame_count)
print("Output:", output_file)
print("File exists:", os.path.exists(output_file))