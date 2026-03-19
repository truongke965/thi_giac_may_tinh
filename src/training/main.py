import sys
import os
import time
import csv
from collections import defaultdict, deque, Counter
from datetime import datetime
import matplotlib.pyplot as plt

import cv2
import numpy as np

sys.path.append(os.path.dirname(__file__))
from centroid_tracker import CentroidTracker
import predict_emotion

# 🎨 Màu theo cảm xúc
emotion_colors = {
    "Angry": (0, 0, 255),
    "Disgust": (0, 128, 0),
    "Fear": (128, 0, 128),
    "Happy": (0, 255, 255),
    "Sad": (255, 0, 0),
    "Surprise": (0, 165, 255),
    "Neutral": (128, 128, 128),
}

# 📁 Cấu hình smoothing và log
SMOOTHING_WINDOW = 5
emotion_history = defaultdict(lambda: deque(maxlen=SMOOTHING_WINDOW))
log_file_path = "emotion_log.csv"

# ✅ Tạo file log nếu chưa tồn tại
if not os.path.exists(log_file_path):
    with open(log_file_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "ID", "Emotion", "Probabilities"])

# 🚀 Webcam + Haar
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Không thể mở webcam.")
    exit()

print("🟢 Đang bật webcam... Nhấn 'q' để thoát.")
tracker = CentroidTracker()
frame_count = 0
prev_time = time.time()
all_emotions_logged = []

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Không đọc được khung hình từ webcam.")
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.convertScaleAbs(frame, alpha=1.1, beta=10)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    objects = tracker.update(faces)

    stats_x = 15
    stats_y = 15

    for object_id, centroid in objects.items():
        for (x, y, w, h) in faces:
            cx, cy = x + w // 2, y + h // 2
            if abs(centroid[0] - cx) < 10 and abs(centroid[1] - cy) < 10:
                face_img = frame[y:y + h, x:x + w]

                if frame_count % 3 == 0:
                    _, emotion, _, probs = predict_emotion.predict_emotion(face_img)
                    if probs is not None:
                        emotion_history[object_id].append(probs)
                        all_emotions_logged.append(emotion)

                        # ✍️ Ghi log .csv
                        with open(log_file_path, mode="a", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow([
                                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                object_id,
                                emotion,
                                ";".join([f"{p:.4f}" for p in probs])
                            ])

                # ✅ Smoothing
                if len(emotion_history[object_id]) > 0:
                    avg_probs = np.mean(emotion_history[object_id], axis=0)
                    smoothed_index = int(np.argmax(avg_probs))
                    smoothed_emotion = predict_emotion.emotion_labels[smoothed_index]
                    color = emotion_colors.get(smoothed_emotion, (0, 255, 0))

                    # 🏷️ Label cảm xúc + ID (Kích thước nền tự động vừa chữ)
                    label = f"ID: {object_id} | {smoothed_emotion}"
                    (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(frame, (x, y - lh - 10), (x + lw + 10, y), color, -1)
                    cv2.putText(frame, label, (x + 5, y - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                    # 📦 Viền khuôn mặt dạng HUD cao cấp (Viền mảnh + Góc dày)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 1)
                    L = max(10, int(w / 4)) 
                    # Góc trên
                    cv2.line(frame, (x, y), (x + L, y), color, 4)
                    cv2.line(frame, (x, y), (x, y + L), color, 4)
                    cv2.line(frame, (x + w, y), (x + w - L, y), color, 4)
                    cv2.line(frame, (x + w, y), (x + w, y + L), color, 4)
                    # Góc dưới
                    cv2.line(frame, (x, y + h), (x + L, y + h), color, 4)
                    cv2.line(frame, (x, y + h), (x, y + h - L), color, 4)
                    cv2.line(frame, (x + w, y + h), (x + w - L, y + h), color, 4)
                    cv2.line(frame, (x + w, y + h), (x + w, y + h - L), color, 4)

                    # 📊 Ô Vuông Thống kê Cảm xúc (Góc màn hình)
                    num_bars = sum(1 for p in avg_probs if p > 0.05)
                    box_height = 30 + num_bars * 25
                    
                    # Nền hộp thống kê & viền
                    cv2.rectangle(frame, (stats_x, stats_y), (stats_x + 140, stats_y + box_height), (30, 30, 30), -1)
                    cv2.rectangle(frame, (stats_x, stats_y), (stats_x + 140, stats_y + box_height), (120, 120, 120), 1)
                    
                    # Tiêu đề
                    cv2.putText(frame, f"ID: {object_id} Stats", (stats_x + 10, stats_y + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                    
                    bar_y = stats_y + 40
                    for i, prob in enumerate(avg_probs):
                        if prob > 0.05:
                            emo = predict_emotion.emotion_labels[i]
                            text_str = f"{emo}: {int(prob * 100)}%"
                            cv2.putText(frame, text_str, (stats_x + 10, bar_y),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                            
                            line_y = bar_y + 7
                            bar_width = int(prob * 100)
                            cv2.line(frame, (stats_x + 10, line_y), (stats_x + 110, line_y), (60, 60, 60), 3)
                            cv2.line(frame, (stats_x + 10, line_y), (stats_x + 10 + bar_width, line_y), color, 3)
                            
                            bar_y += 25
                            
                    stats_y += box_height + 10 # Dịch xuống cho ID tiếp theo (nếu khung hình có 2 khuôn mặt)

    frame_count += 1

    cv2.imshow("Emotion Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Đã đóng webcam.")

# 📊 Biểu đồ tổng kết sau phiên chạy
if all_emotions_logged:
    from matplotlib import pyplot as plt
    emotion_counts = Counter(all_emotions_logged)
    labels = list(emotion_counts.keys())
    values = list(emotion_counts.values())

    # Chuyển đổi màu từ hệ BGR (OpenCV) sang RGB (Matplotlib)
    colors = []
    for label in labels:
        bgr = emotion_colors.get(label, (128, 128, 128))
        colors.append((bgr[2]/255.0, bgr[1]/255.0, bgr[0]/255.0))

    # Tùy chỉnh biểu đồ hình tròn rỗng ở giữa (Donut chart)
    plt.figure(figsize=(8, 6))
    wedges, texts, autotexts = plt.pie(
        values, labels=labels, autopct='%1.1f%%', colors=colors,
        startangle=140, pctdistance=0.85, 
        wedgeprops=dict(width=0.4, edgecolor='white')
    )

    # Chỉnh sửa style chữ bên trong vòng tròn
    for autotext in autotexts:
        autotext.set_color('white') # Chữ % màu trắng nổi bật
        autotext.set_weight('bold')
    
    for text in texts:
        text.set_fontsize(11)
        text.set_weight('bold')

    # Thêm text tổng ở chính giữa tâm
    total_frames = sum(values)
    plt.text(0, 0, f"Tổng\n{total_frames}", ha='center', va='center', fontsize=12, fontweight='bold', color='gray')

    plt.title("Tỷ lệ phân bố Cảm xúc sau phiên chạy", fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.show()
