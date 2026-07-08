import cv2
from ultralytics import YOLO

# Load model
model = YOLO("yolo11n.pt")

# Open video
cap = cv2.VideoCapture("videos/traffic.mp4")

if not cap.isOpened():
    print("Error opening video.")
    exit()

# Video properties
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# Save output video
out = cv2.VideoWriter(
    "output/detected_video.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, verbose=False)

    annotated_frame = results[0].plot()

    counts = {}

    for box in results[0].boxes:
        class_id = int(box.cls)
        class_name = model.names[class_id]

        counts[class_name] = counts.get(class_name, 0) + 1

    y = 30

    for name, count in counts.items():

        cv2.putText(
            annotated_frame,
            f"{name}: {count}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        y += 30

    out.write(annotated_frame)

    cv2.imshow("Video Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("Video saved successfully!")