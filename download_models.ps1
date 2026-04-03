$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path ".\models" | Out-Null

Write-Host "yolo11n.pt yuklanmoqda..."
Invoke-WebRequest -Uri "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt" -OutFile ".\models\yolo11n.pt"

Write-Host "YuNet ONNX yuklanmoqda..."
Invoke-WebRequest -Uri "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" -OutFile ".\models\face_detection_yunet_2023mar.onnx"

Write-Host "Tayyor. Model fayllar models papkaga joylandi."
