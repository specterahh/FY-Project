import cv2
import os
video_folder = r"C:\Users\spect\Desktop\Folder\FY Project\hallway-videos"
output_folder = r"C:\Users\spect\Desktop\Folder\FY Project\extraction_output"
frame_interval = 10                       # 每隔10帧抽1张
target_size = 640                         # 最终统一尺寸640*640
os.makedirs(output_folder, exist_ok=True)

video_exts = ('.mp4', '.avi', '.mov', '.mkv')

for filename in os.listdir(video_folder):
    if not filename.lower().endswith(video_exts):
        continue

    video_path = os.path.join(video_folder, filename)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"无法打开视频: {filename}")
        continue

    frame_count = 0
    saved_count = 0
    video_name = os.path.splitext(filename)[0]

    print(f"正在处理: {filename}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            # 处理竖版视频：如果高度 > 宽度，先裁成横版
            h, w = frame.shape[:2]
            if h > w:
                start_y = (h - w) // 2
                frame = frame[start_y:start_y + w, :]

            # 统一 resize 到 640x640
            frame = cv2.resize(frame, (target_size, target_size))

            save_path = os.path.join(output_folder, f"{video_name}_{saved_count:04d}.jpg")
            cv2.imwrite(save_path, frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"  -> 已保存 {saved_count} 张图片")

print("全部处理完成！")