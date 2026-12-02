import os
from PIL import Image

input_folder = r"C:\Users\spect\Desktop\Folder\FY Project\hallway-photos"
output_folder = r"C:\Users\spect\Desktop\Folder\FY Project\extraction_output"
target_size = 640


os.makedirs(output_folder, exist_ok=True)

# 支持的图片格式
img_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.JPG', '.JPEG', '.PNG')

count = 0
for filename in os.listdir(input_folder):
    if not filename.lower().endswith(img_exts):
        continue

    img_path = os.path.join(input_folder, filename)
    try:
        img = Image.open(img_path).convert('RGB')
        w, h = img.size

        # 先按比例缩放，使短边等于 640，然后从中心裁剪成正方形
        if w > h:
            new_h = target_size
            new_w = int(w * target_size / h)
        else:
            new_w = target_size
            new_h = int(h * target_size / w)

        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        # 中心裁剪成 640x640
        left = (new_w - target_size) // 2
        top = (new_h - target_size) // 2
        img = img.crop((left, top, left + target_size, top + target_size))

        # 保存
        save_name = os.path.splitext(filename)[0] + '.jpg'
        save_path = os.path.join(output_folder, save_name)
        img.save(save_path, quality=95)
        count += 1
        print(f"已处理: {filename}")

    except Exception as e:
        print(f"处理失败 {filename}: {e}")

print(f"\n全部完成，共处理 {count} 张图片")
print(f"保存位置: {output_folder}")