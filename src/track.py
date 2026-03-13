import cv2
from ultralytics import YOLO
from collections import defaultdict

# ====== Настройки ======
video_path = "data/videos/traffic3.mp4"
output_path = "output/output_video.mp4"  # путь сохранения видео
model_path = "yolov8s.pt"
conf_threshold = 0.2
line_y = 400
max_traj_len = 30
pixels_to_meters = 0.05
max_width = 1280
max_height = 720
# =========================

# загрузка модели
model = YOLO(model_path)

# открываем видео
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)

# получаем оригинальный размер видео
orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# масштабируем для записи (сохраняем пропорции)
scale = min(max_width / orig_width, max_height / orig_height)
out_width = int(orig_width * scale)
out_height = int(orig_height * scale)

# VideoWriter для сохранения видео
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (out_width, out_height))

# словари для траекторий
track_history = defaultdict(list)
counted_ids = set()
object_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # трекинг всех объектов
    results = model.track(frame, persist=True, conf=conf_threshold)
    boxes = results[0].boxes

    if boxes.id is not None:
        track_ids = boxes.id.int().cpu().tolist()
        xywh = boxes.xywh.cpu()

        for box, track_id in zip(xywh, track_ids):
            x, y, w, h = box
            cx, cy = float(x), float(y)

            # обновляем траекторию
            track = track_history[track_id]
            track.append((cx, cy))
            if len(track) > max_traj_len:
                track.pop(0)

            # рисуем траекторию
            for i in range(1, len(track)):
                cv2.line(frame, (int(track[i-1][0]), int(track[i-1][1])),
                         (int(track[i][0]), int(track[i][1])),
                         (0,255,0), 2)

            # подсчет объектов при пересечении линии
            if track_id not in counted_ids and cy >= line_y:
                object_count += 1
                counted_ids.add(track_id)

            # оценка скорости
            if len(track) >= 2:
                dx = (track[-1][0] - track[-2][0]) * pixels_to_meters
                dy = (track[-1][1] - track[-2][1]) * pixels_to_meters
                distance = (dx**2 + dy**2)**0.5
                speed_m_s = distance * fps
                speed_kmh = speed_m_s * 3.6
                cv2.putText(frame, f"{int(speed_kmh)} km/h",
                            (int(cx), int(cy)-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)

    # линия подсчета и счетчик
    cv2.line(frame, (0, line_y), (frame.shape[1], line_y), (0,0,255), 2)
    cv2.putText(frame, f"Objects passed: {object_count}", (10,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)

    # наложение аннотаций YOLO
    annotated_frame = results[0].plot()
    frame = cv2.addWeighted(frame, 0.7, annotated_frame, 0.3, 0)

    # масштабирование под экран / запись
    frame_resized = cv2.resize(frame, (out_width, out_height))

    cv2.imshow("Tracking, Counting and Speed", frame_resized)
    out.write(frame_resized)  # записываем кадр

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()