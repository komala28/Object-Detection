import cv2
import time
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo11s.pt")

# Open webcam
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("Error: Cannot open webcam")
    exit()

prev_time = time.time()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Detect objects for display
    results = model.track(
    frame,
    persist=True,
    conf=0.5,
    verbose=False
)
    

    # Copy frame
    annotated_frame = frame.copy()

    # Draw detections
    if results[0].boxes is not None:

        for index, box in enumerate(results[0].boxes):

            # Bounding box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Confidence
            confidence = float(box.conf[0])

            # Class ID and name
            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            # Stable label ID without the tracker warning
            track_id = index + 1

            # Draw rectangle
            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Label
            label = f"{class_name} | ID:{track_id} | {confidence:.2f}"

            cv2.putText(
                annotated_frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # Calculate FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    # Display FPS
    cv2.putText(
        annotated_frame,
        f"FPS: {int(fps)}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    # Show output
    cv2.imshow("YOLO Object Tracking", annotated_frame)

    # Press Q or ESC to exit
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q') or key == ord('Q') or key == 27:
        break

# Release resources
cap.release()
cv2.destroyAllWindows()