import os
import random
import shutil

syn_img = r"C:\Users\spect\Desktop\Folder\FY Project\synthesized_final\images"
syn_label = r"C:\Users\spect\Desktop\Folder\FY Project\synthesized_final\labels"
dfire_img = r"C:\Users\spect\Desktop\Folder\FY Project\D-fire\data\train\images"
dfire_label = r"C:\Users\spect\Desktop\Folder\FY Project\D-fire\data\train\labels"
out_root = r"C:\Users\spect\Desktop\Folder\FY Project\yolo_dataset"

random.seed(42)

def collect_pairs(img_dir, label_dir, max_num=None):
    pairs = []
    for f in os.listdir(img_dir):
        if not f.lower().endswith((".jpg", ".png", ".jpeg")):
            continue
        name = os.path.splitext(f)[0]
        label_path = os.path.join(label_dir, name + ".txt")
        if os.path.exists(label_path):
            pairs.append((os.path.join(img_dir, f), label_path))
    if max_num and len(pairs) > max_num:
        pairs = random.sample(pairs, max_num)
    return pairs

# 收集数据
syn_pairs = collect_pairs(syn_img, syn_label)
dfire_pairs = collect_pairs(dfire_img, dfire_label, max_num=700)

all_pairs = syn_pairs + dfire_pairs
random.shuffle(all_pairs)

# 8:2 划分
split = int(len(all_pairs) * 0.8)
train_pairs = all_pairs[:split]
val_pairs = all_pairs[split:]

print(f"合成数据: {len(syn_pairs)}, D-Fire: {len(dfire_pairs)}")
print(f"训练集: {len(train_pairs)}, 验证集: {len(val_pairs)}")

def copy_pairs(pairs, split_name):
    img_out = os.path.join(out_root, "images", split_name)
    label_out = os.path.join(out_root, "labels", split_name)
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(label_out, exist_ok=True)
    for img_path, label_path in pairs:
        shutil.copy(img_path, os.path.join(img_out, os.path.basename(img_path)))
        shutil.copy(label_path, os.path.join(label_out, os.path.basename(label_path)))

copy_pairs(train_pairs, "train")
copy_pairs(val_pairs, "val")

print("划分完成！")