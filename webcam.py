import cv2
import time
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

prev_time = time.time()

while True:
    # Read frame
    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame.")
        break

    # Perform object detection
    results = model(frame)

    # Draw bounding boxes
    annotated_frame = results[0].plot()

    # Dictionary to count objects
    counts = {}

    # Count all detected objects
    for box in results[0].boxes:
        class_id = int(box.cls)
        class_name = model.names[class_id]

        if class_name in counts:
            counts[class_name] += 1
        else:
            counts[class_name] = 1

    # Display object counts
    y = 30
    for name, count in counts.items():
        cv2.putText(
            annotated_frame,
            f"{name}: {count}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        y += 30

    # Calculate FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    # Display FPS
    cv2.putText(
        annotated_frame,
        f"FPS: {int(fps)}",
        (20, y + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

    # Show webcam
    cv2.imshow("YOLO Object Detection", annotated_frame)

    # Press Q to quit
    key = cv2.waitKey(10)
    if key == ord('q') or key == ord('Q') or key == 27:  # ESC key
        print("Exiting...")
        break

# Release resources
cap.release()
cv2.destroyAllWindows()