from ultralytics import YOLO
import os

print(os.getcwd())   # Shows the current working directory

model = YOLO("yolo11n.pt")

results = model("images/test.jpeg", save=True)

print("Done!")