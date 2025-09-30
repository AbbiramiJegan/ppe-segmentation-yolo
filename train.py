from ultralytics import YOLO

# Load a pretrained YOLOv8n model (you can swap with yolov8s/m/l/x)
model = YOLO("yolov8n.pt")

# Train on your dataset
model.train(
    data="dataset.yaml",   # path to your dataset config
    epochs=100,            # number of training epochs
    imgsz=640              # image size (can adjust for speed/accuracy)
)