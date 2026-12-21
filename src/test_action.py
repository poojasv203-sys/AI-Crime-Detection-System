import cv2

from action_model import ActionModel


VIDEO = "input/cctv_video.mp4"


model = ActionModel()

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    raise RuntimeError("Could not open CCTV video")


frame_count = 0
result = None


while frame_count < 16:

    ret, frame = cap.read()

    if not ret:
        break

    result = model.add_frame(frame)

    frame_count += 1


cap.release()


print()
print("========================================")
print("       ACTION INFERENCE TEST")
print("========================================")

print("Frames processed:", frame_count)

print("Result:")
print(result)

print("========================================")