from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.train(
    data=r"C:\Users\spect\Desktop\Folder\FY Project\yolo_dataset\data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,              # CPU 建议先用小一点的 batch
    name="fire_smoke_corridor",
    patience=10,
    device="cpu",         # 使用 CPU
    workers=4,
    pretrained=True,
    optimizer="AdamW",
    lr0=0.001,
    freeze=10,
)