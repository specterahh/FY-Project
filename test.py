import cv2
import os

# ==================== 这里改成你的路径 ====================
video_folder = r"C:\Users\spect\Desktop\Folder\英方毕设\hallway-videos"          # 改成你放视频的文件夹
output_folder = r"C:\Users\spect\Desktop\Folder\英方毕设\extraction_output"       # 改成你想保存图片的文件夹
frame_interval = 10
target_size = 640
# ======================================================

print("视频文件夹是否存在:", os.path.exists(video_folder))
print("视频文件夹绝对路径:", os.path.abspath(video_folder))
print("输出文件夹绝对路径:", os.path.abspath(output_folder))

os.makedirs(output_folder, exist_ok=True)

video_exts = ('.mp4', '.avi', '.mov', '.mkv', '.MP4', '.AVI', '.MOV', '.MKV')

videos = [f for f in os.listdir(video_folder) if f.lower().endswith(video_exts)]
print(f"找到 {len(videos)} 个视频文件")

if len(videos) == 0:
    print("没有找到视频，请检查 video_folder 路径是否正确")
else:
    for filename in videos:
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
                h, w = frame.shape[:2]
                if h > w:
                    start_y = (h - w) // 2
                    frame = frame[start_y:start_y + w, :]

                frame = cv2.resize(frame, (target_size, target_size))

                save_path = os.path.join(output_folder, f"{video_name}_{saved_count:04d}.jpg")
                success = cv2.imwrite(save_path, frame)
                if success:
                    saved_count += 1
                else:
                    print(f"保存失败: {save_path}")

            frame_count += 1

        cap.release()
        print(f"  -> 已保存 {saved_count} 张图片")

print("全部处理完成！")
print("请到这个路径查看图片:", os.path.abspath(output_folder))