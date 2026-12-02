import os
import cv2
import numpy as np

# ==================== 路径 ====================
dfire_root = r"C:\Users\spect\Desktop\Folder\FY Project\D-fire\data"
output_fire = r"C:\Users\spect\Desktop\Folder\FY Project\materials\fire_png"
output_smoke = r"C:\Users\spect\Desktop\Folder\FY Project\materials\smoke_png"
# =============================================

os.makedirs(output_fire, exist_ok=True)
os.makedirs(output_smoke, exist_ok=True)

split = "train"
img_dir = os.path.join(dfire_root, split, "images")
label_dir = os.path.join(dfire_root, split, "labels")

count_fire = 0
count_smoke = 0

def crop_to_png_with_alpha(img, x1, y1, x2, y2, thresh=50):
    """裁剪并生成带 alpha 的 PNG（暗部变透明）"""
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # 亮度低于阈值的区域变透明
    _, mask = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)

    # 转成 BGRA
    bgra = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = mask
    return bgra

total = len([f for f in os.listdir(label_dir) if f.endswith(".txt")])
print(f"共 {total} 个标注文件，开始提取...")

processed = 0
for label_file in os.listdir(label_dir):
    if not label_file.endswith(".txt"):
        continue

    processed += 1
    if processed % 300 == 0:
        print(f"已处理 {processed}/{total}，火焰 {count_fire}，烟雾 {count_smoke}")

    img_name = label_file.replace(".txt", ".jpg")
    img_path = os.path.join(img_dir, img_name)
    label_path = os.path.join(label_dir, label_file)

    if not os.path.exists(img_path):
        continue

    img = cv2.imread(img_path)
    if img is None:
        continue
    h, w = img.shape[:2]

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls = int(parts[0])
        x_c, y_c, bw, bh = map(float, parts[1:5])

        x1 = int((x_c - bw / 2) * w)
        y1 = int((y_c - bh / 2) * h)
        x2 = int((x_c + bw / 2) * w)
        y2 = int((y_c + bh / 2) * h)

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 - x1 < 30 or y2 - y1 < 30:
            continue

        # 火焰用更高阈值，烟雾用稍低
        thresh = 65 if cls == 1 else 45
        png_img = crop_to_png_with_alpha(img, x1, y1, x2, y2, thresh=thresh)
        if png_img is None:
            continue

        # 如果透明区域太多，就跳过
        if png_img[:, :, 3].mean() < 15:
            continue

        if cls == 1:  # fire
            save_path = os.path.join(output_fire, f"fire_{count_fire:05d}.png")
            cv2.imwrite(save_path, png_img)
            count_fire += 1
        elif cls == 0:  # smoke
            save_path = os.path.join(output_smoke, f"smoke_{count_smoke:05d}.png")
            cv2.imwrite(save_path, png_img)
            count_smoke += 1

print(f"提取完成：火焰 {count_fire} 张，烟雾 {count_smoke} 张")