from ultralytics import YOLO

# Load model - add your location 
model = YOLO(r"E:\SHRDC-Projects\segmentation\runs\detect\train4\weights\best.pt")

# Run streaming inference (processes frame by frame)
results = model.predict(
    source=r"production.mp4",  # video path
    conf=0.1,
    save=True,
    stream=True                # avoids storing everything in RAM
)

# If you also want to inspect detections frame by frame:
for r in results:
    boxes = r.boxes.xyxy  # [x1, y1, x2, y2] format
    classes = r.boxes.cls
    print("Frame detections:", boxes, classes)

print("Inference complete. Check the 'runs/predict' folder for results.")
