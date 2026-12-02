import os
import random
import cv2
import numpy as np

# ==================== 路径 ====================
bg_folder = r"C:\Users\spect\Desktop\Folder\FY Project\extraction_output"
fire_folder = r"C:\Users\spect\Desktop\Folder\FY Project\materials\fire_png"
smoke_folder = r"C:\Users\spect\Desktop\Folder\FY Project\materials\smoke_grabcut"  # 改成这个
output_img = r"C:\Users\spect\Desktop\Folder\FY Project\synthesized_final\images"
output_label = r"C:\Users\spect\Desktop\Folder\FY Project\synthesized_final\labels"
# =============================================

os.makedirs(output_img, exist_ok=True)
os.makedirs(output_label, exist_ok=True)

bg_list = [f for f in os.listdir(bg_folder) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
fire_list = [f for f in os.listdir(fire_folder) if f.endswith(".png")]
smoke_list = [f for f in os.listdir(smoke_folder) if f.endswith(".png")]

print(f"背景: {len(bg_list)}, 火焰: {len(fire_list)}, 烟雾: {len(smoke_list)}")

def paste_png(bg, png, scale_range=(0.07, 0.32)):
    if png is None or len(png.shape) < 3 or png.shape[2] != 4:
        return None, None
    bh, bw = bg.shape[:2]
    bgr = png[:, :, :3]
    alpha = png[:, :, 3].astype(np.float32) / 255.0

    oh, ow = bgr.shape[:2]
    scale = random.uniform(*scale_range)
    nw = max(25, int(ow * scale))
    nh = max(25, int(oh * scale))
    bgr_r = cv2.resize(bgr, (nw, nh))
    alpha_r = cv2.resize(alpha, (nw, nh))
    alpha_r = np.expand_dims(alpha_r, axis=2)

    if alpha_r.mean() < 0.03:
        return None, None

    max_x = bw - nw
    max_y = bh - nh
    if max_x <= 0 or max_y <= 0:
        return None, None

    x1 = random.randint(0, max_x)
    y1 = random.randint(0, max_y)

    roi = bg[y1:y1+nh, x1:x1+nw].astype(np.float32)
    blended = (1 - alpha_r) * roi + alpha_r * bgr_r.astype(np.float32)
    bg[y1:y1+nh, x1:x1+nw] = np.clip(blended, 0, 255).astype(np.uint8)

    x_c = (x1 + nw / 2) / bw
    y_c = (y1 + nh / 2) / bh
    return bg, (x_c, y_c, nw/bw, nh/bh)

num_per_bg = 4
total = 0

for idx, bg_name in enumerate(bg_list):
    if idx % 10 == 0:
        print(f"处理 {idx}/{len(bg_list)}")

    bg = cv2.imread(os.path.join(bg_folder, bg_name))
    if bg is None:
        continue

    for i in range(num_per_bg):
        canvas = bg.copy()
        labels = []

        # 火焰：大部分中等偏大，少部分小
        for _ in range(random.randint(1, 2)):
            if not fire_list:
                break
            fimg = cv2.imread(os.path.join(fire_folder, random.choice(fire_list)), cv2.IMREAD_UNCHANGED)
            # 70% 概率用较大尺寸，30% 用小尺寸
            if random.random() < 0.7:
                scale_range = (0.18, 0.42)
            else:
                scale_range = (0.08, 0.16)
            result = paste_png(canvas, fimg, scale_range)
            if result[0] is not None:
                canvas, box = result
                labels.append(f"1 {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}")

        # 烟雾：同样大部分偏大
        for _ in range(random.randint(0, 2)):
            if not smoke_list:
                break
            simg = cv2.imread(os.path.join(smoke_folder, random.choice(smoke_list)), cv2.IMREAD_UNCHANGED)
            if random.random() < 0.7:
                scale_range = (0.2, 0.48)
            else:
                scale_range = (0.1, 0.18)
            result = paste_png(canvas, simg, scale_range)
            if result[0] is not None:
                canvas, box = result
                labels.append(f"0 {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}")

        if not labels:
            continue

        base = os.path.splitext(bg_name)[0]
        save_name = f"{base}_final_{i:03d}.jpg"
        cv2.imwrite(os.path.join(output_img, save_name), canvas)

        with open(os.path.join(output_label, save_name.replace(".jpg", ".txt")), "w") as f:
            f.write("\n".join(labels))

        total += 1

print(f"合成完成，共 {total} 张")