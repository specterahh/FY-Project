import os
import cv2
import numpy as np

dfire_root = r"C:\Users\spect\Desktop\Folder\FY Project\D-fire\data"
output_smoke = r"C:\Users\spect\Desktop\Folder\FY Project\materials\smoke_grabcut"


os.makedirs(output_smoke, exist_ok=True)

split = "train"
img_dir = os.path.join(dfire_root, split, "images")
label_dir = os.path.join(dfire_root, split, "labels")

count = 0
max_save = 300   # 先少存一点

def grabcut_or_fallback(crop):
    """优先 GrabCut，失败就用亮度阈值兜底"""
    if crop is None or crop.shape[0] < 30 or crop.shape[1] < 30:
        return None

    h, w = crop.shape[:2]
    result = None

    # 尝试 GrabCut
    try:
        mask = np.zeros((h, w), np.uint8)
        rect = (max(1, int(w*0.05)), max(1, int(h*0.05)), 
                max(10, int(w*0.9)), max(10, int(h*0.9)))
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        cv2.grabCut(crop, mask, rect, bgdModel, fgdModel, 3, cv2.GC_INIT_WITH_RECT)
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        if mask2.mean() > 0.03:  # 放宽要求
            result = mask2 * 255
    except:
        pass

    # 如果 GrabCut 失败，用简单亮度阈值兜底
    if result is None:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, result = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
        result = cv2.GaussianBlur(result, (5, 5), 0)
        if result.mean() < 10:
            return None

    bgra = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = result
    return bgra

processed = 0
for label_file in os.listdir(label_dir):
    if not label_file.endswith(".txt") or count >= max_save:
        continue

    processed += 1
    if processed % 300 == 0:
        print(f"已扫描 {processed}，成功 {count}")

    img_path = os.path.join(img_dir, label_file.replace(".txt", ".jpg"))
    if not os.path.exists(img_path):
        continue

    img = cv2.imread(img_path)
    if img is None:
        continue
    ih, iw = img.shape[:2]

    with open(os.path.join(label_dir, label_file), "r") as f:
        lines = f.readlines()

    for line in lines:
        if count >= max_save:
            break
        parts = line.strip().split()
        if len(parts) < 5 or int(parts[0]) != 0:
            continue

        x_c, y_c, bw, bh = map(float, parts[1:5])
        x1 = max(0, int((x_c - bw/2) * iw))
        y1 = max(0, int((y_c - bh/2) * ih))
        x2 = min(iw, int((x_c + bw/2) * iw))
        y2 = min(ih, int((y_c + bh/2) * ih))

        if x2 - x1 < 40 or y2 - y1 < 40:
            continue

        crop = img[y1:y2, x1:x2]
        png = grabcut_or_fallback(crop)
        if png is None:
            continue

        # 再过滤一次：透明太多或太少都不要
        alpha_mean = png[:, :, 3].mean()
        if alpha_mean < 8 or alpha_mean > 220:
            continue

        save_path = os.path.join(output_smoke, f"smoke_{count:05d}.png")
        cv2.imwrite(save_path, png)
        count += 1

print(f"完成，共提取 {count} 张烟雾")