Agar model fayllar yo'q bo'lsa, PowerShell'da quyidagini ishga tushiring:

powershell -ExecutionPolicy Bypass -File .\download_models.ps1

Yoki qo'lda shu fayllarni joylang:
1) models/yolo11n.pt
2) models/face_detection_yunet_2023mar.onnx

Ixtiyoriy:
3) models/best.pt  -> custom object detection model
