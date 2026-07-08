import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open video
cap = cv2.VideoCapture("videos/traffic.mp4")

if not cap.isOpened():
    print("Error opening video")
    exit()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Run detection
    results = model(frame, verbose=False)

    # Draw detections
    annotated_frame = results[0].plot()

    # Draw a virtual counting line
    cv2.line(
        annotated_frame,
        (100, 350),     # Starting point
        (900, 350),     # Ending point
        (0, 0, 255),    # Red color
        3               # Thickness
    )

    cv2.imshow("Vehicle Counter", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()