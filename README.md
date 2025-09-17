# Raspberry-Pi-based-Real-Time-Object-Detection-using-YOLOv8
# Install first (run in terminal if not already installed):
# pip install ultralytics opencv-python torch

from ultralytics import YOLO
import cv2

# Load YOLOv8 pre-trained model (small version is best for Raspberry Pi)
model = YOLO("yolov8n.pt")   # yolov8n = nano model for speed

# Initialize Pi camera (or USB webcam: use 0)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print(" Camera not detected")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLOv8 detection
    results = model(frame)

    # Draw detections on the frame
    annotated_frame = results[0].plot()

    # Show live feed
    cv2.imshow("YOLOv8 Object Detection - Raspberry Pi", annotated_frame)

    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
