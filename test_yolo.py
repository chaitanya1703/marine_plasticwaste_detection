from ultralytics import YOLO

model = YOLO(
    r"C:\MLops\ranvox\waste_detection\output\waste-detection-rural-odisha\runs\waste-detection\train8\weights\best.pt"
)

results = model.val(
    data=r"C:\MLops\ranvox\waste_detection\output\waste-detection-rural-odisha\datasets\data.yaml",
    split="test"
)

print(results)