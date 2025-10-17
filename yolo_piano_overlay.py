# yolo_full88_overlay.py
import cv2
import numpy as np
from ultralytics import YOLO

# =========================
# Config
# =========================
MODEL_PATH = "runs/detect/train/weights/best.pt"  # <-- AJUSTA
CONF_TH = 0.5
IMG_SIZE = 640
BLACK_H_RATIO = 0.60
MERGE_ALL_BOXES = True  # si True, une todas las cajas de 'keyboard' para cubrir todo el piano

# =========================
# Utilidades de dibujo
# =========================
def draw_filled_rect_alpha(frame, x, y, w, h, color_bgr, alpha):
    ov = frame.copy()
    cv2.rectangle(ov, (x, y), (x + w, y + h), color_bgr, -1)
    cv2.addWeighted(ov, alpha, frame, 1 - alpha, 0, frame)

# =========================
# Generación de etiquetas (88 teclas)
# =========================
WHITE_NOTES_ORDER = ['C', 'D', 'E', 'F', 'G', 'A', 'B']
BLACK_AFTER = {'C': 'C#', 'D': 'D#', 'F': 'F#', 'G': 'G#', 'A': 'A#'}  # negras existentes

def generate_full88_labels():
    """
    Blancas: A0, B0, (C1..B7), C8  -> 52 blancas
    Negras entre: C-D, D-E, F-G, G-A, A-B  -> 36 negras
    """
    white_labels = ['A0', 'B0']
    for o in range(1, 8):  # C1..B7
        for n in WHITE_NOTES_ORDER:
            white_labels.append(f"{n}{o}")
    white_labels.append('C8')

    black_specs = []  # pares (index_blanca_izquierda, label_negra)
    for i in range(len(white_labels) - 1):
        note = white_labels[i][0]
        octv = int(white_labels[i][1:])
        if note in BLACK_AFTER:
            black_specs.append((i, f"{BLACK_AFTER[note]}{octv}"))
    return white_labels, black_specs  # 52, 36

def generate_keyboard_layout_full88(x, y, total_w, total_h, black_h_ratio=0.60):
    whites_labels, blacks_spec = generate_full88_labels()
    whites, blacks = [], []

    nW = len(whites_labels)  # 52
    if nW <= 0 or total_w <= 0 or total_h <= 0:
        return whites, blacks

    ww = total_w / float(nW)
    # Blancas
    for i, lab in enumerate(whites_labels):
        kx = int(round(x + i * ww))
        whites.append({'rect': (kx, y, int(round(ww)), total_h), 'label': lab})

    # Negras
    bw = int(round(ww * 0.6))
    bh = int(round(total_h * black_h_ratio))
    for i_left, blabel in blacks_spec:
        if i_left + 1 >= len(whites):
            continue
        L = whites[i_left]['rect']
        R = whites[i_left + 1]['rect']
        left_edge = L[0] + L[2]
        right_edge = R[0]
        cx = int((left_edge + right_edge) / 2)
        kx = int(cx - bw // 2)
        blacks.append({'rect': (kx, y, bw, bh), 'label': blabel})

    return whites, blacks

def draw_keyboard_full88(frame, x, y, w, h, black_h_ratio=0.60):
    whites, blacks = generate_keyboard_layout_full88(x, y, w, h, black_h_ratio)

    # Blancas
    for k in whites:
        kx, ky, kw, kh = k['rect']
        draw_filled_rect_alpha(frame, kx, ky, kw, kh, (245, 245, 245), 0.85)
        cv2.rectangle(frame, (kx, ky), (kx + kw, ky + kh), (30, 30, 30), 1)
        cx, cy = kx + kw // 2, ky + int(kh * 0.86)
        cv2.putText(frame, k['label'], (cx - 14, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (10, 10, 10), 1, cv2.LINE_AA)

    # Negras
    for k in blacks:
        kx, ky, kw, kh = k['rect']
        draw_filled_rect_alpha(frame, kx, ky, kw, kh, (25, 25, 25), 0.95)
        cv2.rectangle(frame, (kx, ky), (kx + kw, ky + kh), (0, 0, 0), 1)
        cx, cy = kx + kw // 2, ky + int(kh * 0.82)
        cv2.putText(frame, k['label'], (cx - 16, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (235, 235, 235), 1, cv2.LINE_AA)

# =========================
# Detección + Overlay
# =========================
def main():
    model = YOLO(MODEL_PATH)

    # Cam: cambia backend si hace falta (Windows: CAP_DSHOW | macOS: CAP_AVFOUNDATION)
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("No se pudo abrir la cámara"); return

    # cap = cv2.VideoCapture("http://172.20.19.233:8080/video")

    # while True:
    #     ret, frame = cap.read()
    #     if not ret:
    #         break
    #     cv2.imshow("Camara Celular", frame)
    #     if cv2.waitKey(1) & 0xFF == 27:
    #         break

    while True:
        ok, frame = cap.read()
        if not ok: break

        results = model.predict(source=frame, imgsz=IMG_SIZE, conf=CONF_TH, verbose=False)
        det = results[0]

        roi = None
        xs, ys, Xs, Ys = [], [], [], []
        if det.boxes is not None and len(det.boxes) > 0:
            for b in det.boxes:
                # si tu dataset tiene 1 sola clase, esto es redundante pero seguro
                if int(b.cls.item()) != 0:
                    continue
                x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                if MERGE_ALL_BOXES:
                    xs.append(x1); ys.append(y1); Xs.append(x2); Ys.append(y2)
                else:
                    xs = [x1]; ys = [y1]; Xs = [x2]; Ys = [y2]
                    break

        if xs:
            x1 = min(xs); y1 = min(ys); x2 = max(Xs); y2 = max(Ys)
            pad = int(max(2, min(x2 - x1, y2 - y1) * 0.04))
            rx = max(0, x1 + pad); ry = max(0, y1 + pad)
            rw = max(10, (x2 - x1) - 2 * pad); rh = max(10, (y2 - y1) - 2 * pad)
            roi = (rx, ry, rw, rh)

        if roi is not None:
            rx, ry, rw, rh = roi
            cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), (0, 255, 255), 2)
            draw_keyboard_full88(frame, rx, ry, rw, rh, black_h_ratio=BLACK_H_RATIO)
        else:
            cv2.putText(frame, "No keyboard detected", (20, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 255), 2)

        cv2.imshow("YOLO + Full 88 Overlay", frame)
        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord('q')):  # ESC o q
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
