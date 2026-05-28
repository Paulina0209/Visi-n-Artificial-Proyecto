"""
nut_belt_main.py

Versión integrada del clasificador de tuercas métricas para banda transportadora.

Combina:
- captura_tuercas.py   -> detección de tuerca en la ROI de la banda
- predict_nut.py       -> clasificación con modelo YOLO
- comunicación serial  -> activación de válvula/desviador en ESP32

Cuando la tuerca queda centrada en la ROI:
    1. Se recorta el ROI de la tuerca
    2. Se clasifica con el modelo YOLO
    3. Se activa la válvula/desviador correspondiente en la ESP32
    4. Se guarda la imagen (opcional)

Modos:
    Cámara en vivo : python nut_belt_main.py --model best_nuts.pt --port COM5
    Desde video    : python nut_belt_main.py --model best_nuts.pt --port COM5 --video ruta/video.avi
    Sin ESP32      : python nut_belt_main.py --model best_nuts.pt   (modo simulación)

Controles:
    ESC -> salir
    S   -> activar/desactivar guardado de imágenes
"""

from __future__ import annotations

import os
import time
import argparse
from datetime import datetime

import cv2
import numpy as np

from predict_nut import NutClassifier, CATEGORY_COLORS, CATEGORY_LABELS

# Serial es opcional — si no hay ESP32 corre en simulación
try:
    import serial
    import serial.tools.list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False
    print("[AVISO] pyserial no instalado. Correr sin ESP32.")
    print("        Instalar con: pip install pyserial")


# =====================================================
# CONFIGURACION GENERAL
# =====================================================
CAMERA_INDEX  = 0
USE_DSHOW     = True

FRAME_WIDTH   = 700
FRAME_HEIGHT  = 420

CENTER_TOLERANCE_PX   = 25    # más margen que monedas (tuercas más voluminosas)
MIN_CONTOUR_AREA      = 4000
SAVE_MARGIN_PX        = 20
EMPTY_FRAMES_TO_REARM = 10
SHOW_MASK             = False  # True para depuración de máscara

# Morfología adaptada a tuercas metálicas (ver captura_tuercas.py)
KERNEL_OPEN  = np.ones((7,  7),  np.uint8)
KERNEL_CLOSE = np.ones((13, 13), np.uint8)

# Byte enviado a ESP32 por categoría de tuerca
CATEGORY_TO_VALVE: dict[str, bytes] = {
    "M3": b'1',
    "M4": b'2',
    "M5": b'3',
    "M7": b'4',
    "M9": b'5',
}


# =====================================================
# VARIABLES GLOBALES
# =====================================================
line_in_x     = 200
line_out_x    = 500
selected_line = None

capture_armed = True
empty_counter = 0


# =====================================================
# UTILIDADES
# =====================================================
def clamp(value, low, high):
    return max(low, min(high, value))


def mouse_callback(event, x, y, flags, param):
    global line_in_x, line_out_x, selected_line

    if event == cv2.EVENT_LBUTTONDOWN:
        if abs(x - line_in_x) < 12:
            selected_line = "in"
        elif abs(x - line_out_x) < 12:
            selected_line = "out"

    elif event == cv2.EVENT_MOUSEMOVE and selected_line is not None:
        h, w = param["shape"][:2]
        x = clamp(x, 5, w - 5)
        if selected_line == "in":
            line_in_x = min(x, line_out_x - 60)
        elif selected_line == "out":
            line_out_x = max(x, line_in_x + 60)

    elif event == cv2.EVENT_LBUTTONUP:
        selected_line = None


def get_roi_bounds(frame):
    h, w = frame.shape[:2]
    x0 = clamp(min(line_in_x, line_out_x), 0, w - 1)
    x1 = clamp(max(line_in_x, line_out_x), 1, w)
    return x0, x1


# =====================================================
# DETECCIÓN DE TUERCA  (igual que captura_tuercas.py)
# =====================================================
def build_nut_mask(roi):
    """
    Combina umbral Otsu + bordes Canny para lidiar con los
    reflejos irregulares del metal y el hueco central de la tuerca.
    """
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    # Umbral Otsu — zonas brillantes del metal
    otsu_val, mask_otsu = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    min_threshold = 60
    if otsu_val < min_threshold:
        _, mask_otsu = cv2.threshold(gray, min_threshold, 255, cv2.THRESH_BINARY)

    # Canny + relleno de contorno — silueta hexagonal
    edges = cv2.Canny(gray, 40, 120)
    kernel_edge = np.ones((5, 5), np.uint8)
    edges_dilated = cv2.dilate(edges, kernel_edge, iterations=2)
    mask_edges = np.zeros_like(edges_dilated)
    contours_e, _ = cv2.findContours(edges_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours_e:
        cv2.drawContours(mask_edges, contours_e, -1, 255, -1)

    mask = cv2.bitwise_or(mask_otsu, mask_edges)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  KERNEL_OPEN,  iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL_CLOSE, iterations=3)
    return mask


def is_nut_shape(contour, roi_shape):
    """Filtros geométricos para descartar falsos positivos."""
    area = cv2.contourArea(contour)
    if area < MIN_CONTOUR_AREA:
        return False

    x, y, w, h = cv2.boundingRect(contour)
    if w < 30 or h < 30:
        return False

    aspect = w / max(1, h)
    if not (0.45 < aspect < 2.2):
        return False

    area_box = w * h
    fill = area / max(1, area_box)
    if not (0.45 < fill < 0.92):
        return False

    roi_h, roi_w = roi_shape[:2]
    roi_ratio = area_box / max(1, roi_w * roi_h)
    if roi_ratio > 0.75:
        return False

    return True


def detect_piece_contour(frame):
    x0, x1 = get_roi_bounds(frame)
    roi = frame[:, x0:x1]

    if roi.size == 0:
        return None, np.zeros((FRAME_HEIGHT, 1), dtype=np.uint8)

    mask = build_nut_mask(roi)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask

    valid = [c for c in contours if is_nut_shape(c, roi.shape)]
    if not valid:
        return None, mask

    piece = max(valid, key=cv2.contourArea)
    piece_global = piece.copy()
    piece_global[:, 0, 0] += x0
    return piece_global, mask


def contour_info(contour):
    x, y, w, h = cv2.boundingRect(contour)
    m = cv2.moments(contour)
    if abs(m["m00"]) > 1e-6:
        cx = int(m["m10"] / m["m00"])
        cy = int(m["m01"] / m["m00"])
    else:
        cx = x + w // 2
        cy = y + h // 2
    return x, y, w, h, cx, cy


# =====================================================
# RECORTE DE TUERCA
# =====================================================
def crop_nut(frame, bbox):
    x, y, w, h = bbox
    H, W = frame.shape[:2]
    x0 = max(0, x - SAVE_MARGIN_PX)
    y0 = max(0, y - SAVE_MARGIN_PX)
    x1 = min(W, x + w + SAVE_MARGIN_PX)
    y1 = min(H, y + h + SAVE_MARGIN_PX)
    return frame[y0:y1, x0:x1]


# =====================================================
# INTERFAZ VISUAL
# =====================================================
def draw_interface(frame, contour=None, last_category=None, last_conf=0.0,
                   nut_counts=None, serial_ok=False, just_classified=False,
                   saving_enabled=False):
    x0, x1 = get_roi_bounds(frame)
    h, w = frame.shape[:2]
    roi_center_x = (x0 + x1) // 2

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (x0, h), (0, 0, 0), -1)
    cv2.rectangle(overlay, (x1, 0), (w, h), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.20, frame, 0.80, 0)

    cv2.line(frame, (x0, 0), (x0, h), (255,   0,   0), 2)
    cv2.line(frame, (x1, 0), (x1, h), (  0,   0, 255), 2)
    cv2.line(frame, (roi_center_x, 0), (roi_center_x, h), (0, 255, 255), 1)

    cv2.putText(frame, "ENTRA",  (x0 + 5, 25),         cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 0, 0), 2)
    cv2.putText(frame, "SALE",   (x1 - 65, 25),        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
    cv2.putText(frame, "CENTRO", (roi_center_x + 5, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 180, 180), 1)

    # Contorno detectado + tamaño en píxeles
    if contour is not None:
        x, y, bw, bh, cx, cy = contour_info(contour)
        cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2)
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 180, 255), 2)
        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
        cv2.putText(frame, f"{bw}x{bh}px", (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)

    # Panel de conteo por talla
    panel_bg = frame.copy()
    cv2.rectangle(panel_bg, (0, 70), (210, 270), (20, 20, 20), -1)
    frame = cv2.addWeighted(panel_bg, 0.55, frame, 0.45, 0)

    cv2.putText(frame, "CONTEO:", (8, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    if nut_counts:
        y_txt = 108
        for cat, count in nut_counts.items():
            label = CATEGORY_LABELS.get(cat, cat)
            color = CATEGORY_COLORS.get(cat, (200, 200, 200))
            cv2.putText(frame, f"{label}: {count}", (8, y_txt),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
            y_txt += 20

    # Estado de captura
    state       = "ARMADO" if capture_armed else "ESPERANDO SALIDA"
    color_state = (0, 180, 0) if capture_armed else (0, 140, 255)
    cv2.putText(frame, f"Captura: {state}", (15, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_state, 1)

    # Guardado activo
    save_txt = "GUARDADO: ON  (S)" if saving_enabled else "GUARDADO: OFF (S)"
    save_col = (0, 200, 0) if saving_enabled else (100, 100, 100)
    cv2.putText(frame, save_txt, (15, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, save_col, 1)

    # Resultado de clasificación
    if just_classified and last_category:
        color = CATEGORY_COLORS.get(last_category, (255, 255, 255))
        label = CATEGORY_LABELS.get(last_category, last_category)
        valve = CATEGORY_TO_VALVE.get(last_category, b'?').decode()
        cv2.putText(frame, f"{label}  ({last_conf:.0%})",
                    (x0 + 10, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        cv2.putText(frame, f"Valvula {valve}",
                    (x0 + 10, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

    # Estado ESP32
    esp_txt = "ESP32: CONECTADA" if serial_ok else "ESP32: SIN CONEXION"
    esp_col = (0, 255, 0)  if serial_ok else (0, 0, 255)
    cv2.putText(frame, esp_txt, (w - 210, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, esp_col, 1, cv2.LINE_AA)

    return frame


# =====================================================
# CONEXION SERIAL ESP32
# =====================================================
def init_serial(port: str | None, baud: int):
    if not SERIAL_AVAILABLE:
        return None

    if port is None:
        keywords = ["cp210", "ch340", "ftdi", "esp32", "usb serial", "uart"]
        for p in serial.tools.list_ports.comports():
            if any(k in (p.description or "").lower() for k in keywords):
                port = p.device
                print(f"[SERIAL] ESP32 detectada en {port}")
                break

    if port is None:
        print("[SERIAL] No se encontró ESP32. Modo simulación.")
        return None

    try:
        conn = serial.Serial(port, baud, timeout=1)
        time.sleep(2)
        print(f"[SERIAL] Conectado a {port} @ {baud} baud.")
        return conn
    except Exception as e:
        print(f"[SERIAL] No se pudo abrir {port}: {e}")
        return None


def activate_valve(serial_conn, category: str):
    command = CATEGORY_TO_VALVE.get(category, b'5')
    label   = CATEGORY_LABELS.get(category, category)
    if serial_conn and serial_conn.is_open:
        try:
            serial_conn.write(command)
            print(f"[VÁLVULA] {command.decode()} -> {label}")
        except Exception as e:
            print(f"[SERIAL ERROR] {e}")
    else:
        print(f"[SIMULACIÓN] Válvula {command.decode()} -> {label}")


# =====================================================
# GUARDADO OPCIONAL
# =====================================================
def save_nut_image(crop: np.ndarray, category: str, save_folder: str) -> None:
    folder = os.path.join(save_folder, category)
    os.makedirs(folder, exist_ok=True)
    filename = datetime.now().strftime("tuerca_%Y%m%d_%H%M%S_%f.png")
    path = os.path.join(folder, filename)
    ok, buf = cv2.imencode(".png", crop)
    if ok:
        buf.tofile(path)


# =====================================================
# MAIN
# =====================================================
def main():
    global capture_armed, empty_counter

    parser = argparse.ArgumentParser(description="Clasificador de tuercas métricas en banda transportadora.")
    parser.add_argument("--model",       required=True,  help="Ruta al modelo YOLO entrenado (best_nuts.pt).")
    parser.add_argument("--port",        default=None,   help="Puerto serial ESP32 (ej: COM5). Auto-detecta si no se indica.")
    parser.add_argument("--baud",        type=int, default=9600, help="Velocidad serial (default: 9600).")
    parser.add_argument("--video",       default=None,   help="Ruta a video. Si no se indica, usa la cámara.")
    parser.add_argument("--camera",      type=int, default=CAMERA_INDEX, help="Índice de cámara (default: 0).")
    parser.add_argument("--conf",        type=float, default=0.40, help="Confianza mínima YOLO (default: 0.40).")
    parser.add_argument("--save-folder", default=None,
                        help="Carpeta para guardar recortes clasificados por talla. Si no se indica, no guarda.")
    args = parser.parse_args()

    # ── Clasificador YOLO ──────────────────────────────────────────────
    print(f"[INFO] Cargando modelo: {args.model}")
    classifier = NutClassifier(args.model, conf=args.conf)

    # ── Serial ESP32 ───────────────────────────────────────────────────
    serial_conn = init_serial(args.port, args.baud)
    serial_ok   = serial_conn is not None and serial_conn.is_open

    # ── Fuente de video ────────────────────────────────────────────────
    source  = args.video if args.video else args.camera
    backend = cv2.CAP_DSHOW if (USE_DSHOW and args.video is None) else 0
    cap = cv2.VideoCapture(source, backend) if args.video is None else cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] No se pudo abrir la fuente: {source}")
        return

    mode = f"VIDEO: {args.video}" if args.video else f"CÁMARA índice {args.camera}"
    print(f"[INFO] Fuente: {mode}")
    print("[INFO] ESC para salir | S para activar/desactivar guardado de imágenes")

    # ── Estado ─────────────────────────────────────────────────────────
    nut_counts: dict[str, int] = {cat: 0 for cat in CATEGORY_TO_VALVE}
    last_category: str | None  = None
    last_conf: float           = 0.0
    classified_display_frames  = 0
    saving_enabled             = args.save_folder is not None

    cv2.namedWindow("Clasificador de Tuercas")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Fin de video o cámara desconectada.")
            break

        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        cv2.setMouseCallback("Clasificador de Tuercas", mouse_callback, {"shape": frame.shape})

        raw_frame = frame.copy()
        contour, mask = detect_piece_contour(frame)

        just_classified = False

        if contour is not None:
            empty_counter = 0
            x, y, bw, bh, cx, cy = contour_info(contour)
            x0, x1 = get_roi_bounds(frame)
            roi_center_x = (x0 + x1) // 2

            centered      = abs(cx - roi_center_x) <= CENTER_TOLERANCE_PX
            safely_inside = (x > x0 + 3) and (x + bw < x1 - 3)

            if capture_armed and centered and safely_inside:

                # ── CLASIFICACIÓN ──────────────────────────────────────
                crop = crop_nut(raw_frame, (x, y, bw, bh))

                if crop.size > 0:
                    category, confidence = classifier.classify(crop)

                    # Activar válvula/desviador ESP32
                    activate_valve(serial_conn, category)

                    # Actualizar estado
                    last_category  = category
                    last_conf      = confidence
                    nut_counts[category] = nut_counts.get(category, 0) + 1
                    just_classified = True
                    classified_display_frames = 25

                    print(f"[TUERCA] {CATEGORY_LABELS.get(category, category)} | "
                          f"conf: {confidence:.2%}")

                    # Guardar imagen si está activado
                    if saving_enabled and args.save_folder:
                        save_nut_image(crop, category, args.save_folder)

                capture_armed = False

        else:
            empty_counter += 1
            if empty_counter >= EMPTY_FRAMES_TO_REARM:
                capture_armed = True

        if classified_display_frames > 0:
            classified_display_frames -= 1
            just_classified = True

        display = draw_interface(
            frame,
            contour=contour,
            last_category=last_category,
            last_conf=last_conf,
            nut_counts=nut_counts,
            serial_ok=serial_ok,
            just_classified=just_classified,
            saving_enabled=saving_enabled,
        )

        if SHOW_MASK:
            cv2.imshow("Mascara_ROI", mask)

        cv2.imshow("Clasificador de Tuercas", display)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:   # ESC
            break
        elif key == ord('s') or key == ord('S'):
            saving_enabled = not saving_enabled
            print(f"[INFO] Guardado {'activado' if saving_enabled else 'desactivado'}")

    # ── Cierre ──────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    if serial_conn and serial_conn.is_open:
        serial_conn.close()

    print("\n── RESUMEN ──────────────────────")
    for cat, count in nut_counts.items():
        print(f"  {CATEGORY_LABELS.get(cat, cat)}: {count}")
    print("─────────────────────────────────")


if __name__ == "__main__":
    main()
