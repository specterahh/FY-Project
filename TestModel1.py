from ultralytics import YOLO
import os

# ==================== 路径 ====================
model_path = r"C:\Users\spect\Desktop\Folder\FY Project\runs\detect\fire_smoke_corridor\weights\best.pt"
test_folder = r"C:\Users\spect\Desktop\Folder\FY Project\test1"
save_dir = r"C:\Users\spect\Desktop\Folder\FY Project\detect_results"
# =============================================

os.makedirs(save_dir, exist_ok=True)

model = YOLO(model_path)

results = model.predict(
    source=test_folder,
    save=True,
    save_txt=True,
    project=save_dir,
    name="test1",
    conf=0.25,
    imgsz=640,
    device="cpu"
)

print("检测完成！")
print(f"带框结果保存在: {save_dir}\\test1")