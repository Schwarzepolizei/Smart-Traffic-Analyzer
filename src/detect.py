import cv2
from ultralytics import YOLO

# загрузка модели
model = YOLO("yolov8s.pt")

# путь к видео
video_path = "data/videos/traffic.mp4"

cap = cv2.VideoCapture(video_path)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # детекция
    results = model(frame)

    # отрисовка боксов
    annotated_frame = results[0].plot()

    cv2.imshow("Traffic Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()