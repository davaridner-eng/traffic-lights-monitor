import os
import time
import cv2
import numpy as np
from ultralytics import YOLO
from detector import TrafficLightAnalyzer


def main():
    images_dir = "images"
    model_path = "best_segment.pt"

    print(f"Загрузка модели {model_path}...")
    if not os.path.exists(model_path):
        print(f"Ошибка: файл модели {model_path} не найден!")
        return

    model = YOLO(model_path)
    analyzer = TrafficLightAnalyzer()

    if not os.path.exists(images_dir):
        os.makedirs(images_dir, exist_ok=True)
        print(f"Папка '{images_dir}' создана. Положите туда картинки.")
        return

    valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    image_files = sorted([f for f in os.listdir(images_dir) if f.lower().endswith(valid_exts)])

    total_images = len(image_files)
    if total_images == 0:
        print(f"В папке '{images_dir}' нет изображений.")
        return

    print(f"Найдено изображений: {total_images}")
    print("Управление: Пробел — пауза/пропуск, ESC — выход.")

    cv2.namedWindow("Traffic Light Evaluator", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Traffic Light Evaluator", 1024, 768)

    for idx, filename in enumerate(image_files, start=1):
        img_path = os.path.join(images_dir, filename)
        frame = cv2.imread(img_path)

        if frame is None:
            continue

        results = model(frame, verbose=False)[0]
        traffic_states = []
        
        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy() if results.boxes.cls is not None else []
            confs = results.boxes.conf.cpu().numpy() if results.boxes.conf is not None else []

            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box[:4])
                cls_id = int(classes[i]) if i < len(classes) else 0
                conf = float(confs[i]) if i < len(confs) else 0.0
                class_name = model.names.get(cls_id, str(cls_id))

                fh, fw = frame.shape[:2]
                cx1, cy1 = max(0, x1), max(0, y1)
                cx2, cy2 = min(fw, x2), min(fh, y2)
                crop = frame[cy1:cy2, cx1:cx2] if (cx2 > cx1 and cy2 > cy1) else np.array([])

                state = analyzer.classify_state(crop)
                traffic_states.append((class_name, state, conf))

                color = (0, 255, 0) if state in ("RED", "YELLOW", "GREEN") else (0, 0, 255)
                if state == "CONFLICT":
                    color = (0, 165, 255)

                cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), color, 2)
                cv2.putText(frame, f"{class_name}: {state} ({conf:.2f})", (cx1, max(25, cy1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if results.masks is not None:
            try:
                annotated_frame = results.plot(boxes=False)
                frame = cv2.addWeighted(frame, 0.7, annotated_frame, 0.3, 0)
            except Exception:
                pass

        if not traffic_states:
            eval_str = "НЕТ СВЕТОФОРОВ (OFF)"
        else:
            states = [st[1] for st in traffic_states]
            if "CONFLICT" in states:
                eval_str = "ОШИБКА / КОНФЛИКТ"
            elif any(s in ("RED", "YELLOW", "GREEN") for s in states):
                active = [s for s in states if s in ("RED", "YELLOW", "GREEN")]
                eval_str = f"РАБОТАЕТ ({', '.join(set(active))})"
            else:
                eval_str = "ВЫКЛЮЧЕН (OFF)"

        print(f"[{idx}/{total_images}] {filename} -> {eval_str}")

        cv2.putText(frame, f"Progress: {idx}/{total_images} ({filename})", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3)
        cv2.putText(frame, f"Progress: {idx}/{total_images} ({filename})", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)

        eval_color = (0, 255, 0) if "РАБОТАЕТ" in eval_str else (0, 0, 255)
        cv2.putText(frame, f"Evaluation: {eval_str}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
        cv2.putText(frame, f"Evaluation: {eval_str}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, eval_color, 2)

        cv2.putText(frame, "Next in ~4.5s (Space to pause, Esc to exit)", (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        cv2.imshow("Traffic Light Evaluator", frame)

        start_time = time.time()
        while (time.time() - start_time) < 4.5:
            key = cv2.waitKey(50) & 0xFF
            if key == 27:
                cv2.destroyAllWindows()
                return
            elif key == 32:
                while True:
                    k2 = cv2.waitKey(100) & 0xFF
                    if k2 == 27:
                        cv2.destroyAllWindows()
                        return
                    elif k2 != 255:
                        break
                break

    cv2.destroyAllWindows()
    print("Готово!")


if __name__ == "__main__":
    main()
