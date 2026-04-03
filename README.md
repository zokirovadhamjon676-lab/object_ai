# Object AI Vision Pro

Bu loyiha rasm, video va kamera orqali:
- obyekt aniqlash
- obyektlarni sanash
- videoda obyektni kuzatish
- YuNet ONNX bilan face detection

vazifalarini bajaradi.

## Muhim eslatma
Face detection aniqligini maksimal qilish mumkin, lekin real tizimda **100% kafolatlab bo'lmaydi**. Kamera sifati, yoritish, rakurs va model sifati natijaga ta'sir qiladi.

## Ishga tushirish

### 1) Model fayllarni yuklash
PowerShell:
```powershell
powershell -ExecutionPolicy Bypass -File .\download_models.ps1
```

### 2) Dastur ishga tushirish
CMD:
```cmd
run_windows.cmd
```

Brauzer odatda avtomatik ochiladi:
```text
http://127.0.0.1:5000
```

## Model fayllar
`models/` ichida quyidagilar bo'lishi kerak:
- `yolo11n.pt`
- `face_detection_yunet_2023mar.onnx`

Agar o'zing train qilgan kuchliroq model bo'lsa:
- `best.pt` ni `models/best.pt` qilib qo'ying

Shunda tizim avtomatik custom modelni ishlatadi.

## Video nega tezroq ko'rinadi?
- yuklangan original video brauzerda darrov local preview bo'ladi
- qayta ishlangan video esa background job orqali tayyorlanadi
- progress panel bor
- natija MJPEG stream ko'rinishida barqaror preview qilinadi

## EXE qilish
`build_exe.cmd` ni ishlating.
