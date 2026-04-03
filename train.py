from ultralytics import YOLO

# O'zingning dataset yo'lingni to'g'rilab qo'ying
# data/custom_objects.yaml ichida class va path bo'lishi kerak

model = YOLO("yolo11n.pt")
model.train(data="data/custom_objects.yaml", epochs=50, imgsz=640, batch=8)
