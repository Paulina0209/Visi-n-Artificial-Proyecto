"""
predict_nut.py

Clasifica una tuerca desde un ROI de imagen usando un modelo YOLO de clasificación.

Categorías soportadas:
    0  -> M3
    1  -> M4
    2  -> M5
    3  -> M7
    4  -> M9

Uso standalone:
    python predict_nut.py --source tuerca.jpg --model best_nuts.pt --show

Uso desde otro script:
    from predict_nut import NutClassifier
    classifier = NutClassifier("best_nuts.pt")
    category, confidence = classifier.classify(roi_bgr)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


# ─────────────────────────────────────────────
#  Mapeo de clases del modelo a categorías del sistema
#  Los nombres deben coincidir exactamente con las carpetas del dataset
# ─────────────────────────────────────────────
CLASS_TO_CATEGORY = {
    "Tuercas m3": "M3",
    "Tuercas m4": "M4",
    "Tuercas m5": "M5",
    "Tuercas m7": "M7",
    "Tuercas m9": "M9",
    # aliases anteriores por si acaso
    "M3": "M3", "M4": "M4", "M5": "M5", "M7": "M7", "M9": "M9",
    "m3": "M3", "m4": "M4", "m5": "M5", "m7": "M7", "m9": "M9",
}

# Categorías válidas (orden canónico)
CATEGORIES = ["M3", "M4", "M5", "M7", "M9"]

# Colores BGR para visualización por categoría
CATEGORY_COLORS = {
    "M3": (0,   255,   0),    # verde       — tuerca más pequeña
    "M4": (255, 165,   0),    # naranja
    "M5": (0,   215, 255),    # amarillo-dorado
    "M7": (200,   0, 200),    # magenta
    "M9": (0,     0, 255),    # rojo        — tuerca más grande
}

# Etiquetas legibles para mostrar en pantalla
CATEGORY_LABELS = {
    "M3": "Tuerca M3",
    "M4": "Tuerca M4",
    "M5": "Tuerca M5",
    "M7": "Tuerca M7",
    "M9": "Tuerca M9",
}


@dataclass
class NutDetection:
    category: str                        # categoría normalizada (ej: "M5")
    raw_label: str                       # label original del modelo
    confidence: float
    box: tuple[int, int, int, int]       # x1, y1, x2, y2


class NutClassifier:
    """
    Clasifica tuercas en un ROI usando un modelo YOLO de detección/clasificación.

    El modelo puede ser:
    - Clasificación YOLO (classify): devuelve probabilidades por clase.
    - Detección YOLO (detect): devuelve boxes con clase.

    El clasificador elige automáticamente el modo según el tipo de modelo cargado.
    """

    def __init__(
        self,
        model_path: str | Path = "best_nuts.pt",
        conf: float = 0.40,
        imgsz: int = 224,
        device: str | None = None,
    ) -> None:
        self.model_path = str(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.model = YOLO(self.model_path)

    def classify(self, roi_bgr: np.ndarray) -> tuple[str, float]:
        """
        Recibe una imagen BGR de la tuerca y retorna:
        - categoría: una de CATEGORIES o 'desconocida'
        - confidence: confianza de la predicción (0.0 a 1.0)
        """
        if roi_bgr is None or roi_bgr.size == 0:
            return "desconocida", 0.0

        results = self.model.predict(
            source=roi_bgr,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        if not results:
            return "desconocida", 0.0

        result = results[0]
        names: dict[int, str] = result.names

        # ── Modo clasificación (classify) ──────────────────────────────
        if result.probs is not None:
            top1_id   = int(result.probs.top1)
            top1_conf = float(result.probs.top1conf.item())
            raw_label = str(names.get(top1_id, top1_id))
            category  = CLASS_TO_CATEGORY.get(raw_label, "desconocida")
            return category, top1_conf

        # ── Modo detección (detect) ────────────────────────────────────
        if result.boxes is not None and len(result.boxes) > 0:
            best_box  = max(result.boxes, key=lambda b: float(b.conf[0].item()))
            cls_id    = int(best_box.cls[0].item())
            raw_label = str(names.get(cls_id, cls_id))
            confidence = float(best_box.conf[0].item())
            category  = CLASS_TO_CATEGORY.get(raw_label, "desconocida")
            return category, confidence

        return "desconocida", 0.0

    def detect_all(self, frame: np.ndarray) -> list[NutDetection]:
        """
        Corre el modelo sobre un frame completo y retorna todas las tuercas detectadas.
        Útil cuando el modelo ya detecta y clasifica directamente en el frame.
        """
        if frame is None or frame.size == 0:
            return []

        results = self.model.predict(
            source=frame,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        if not results:
            return []

        result = results[0]
        names: dict[int, str] = result.names
        detections: list[NutDetection] = []

        if result.boxes is None:
            return []

        for box in result.boxes:
            cls_id    = int(box.cls[0].item())
            raw_label = str(names.get(cls_id, cls_id))
            confidence = float(box.conf[0].item())
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int).tolist()
            category = CLASS_TO_CATEGORY.get(raw_label, "desconocida")
            detections.append(
                NutDetection(
                    category=category,
                    raw_label=raw_label,
                    confidence=confidence,
                    box=(x1, y1, x2, y2),
                )
            )

        return detections

    @staticmethod
    def draw(frame: np.ndarray, detections: list[NutDetection]) -> np.ndarray:
        """Dibuja boxes y etiquetas sobre el frame."""
        output = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det.box
            color = CATEGORY_COLORS.get(det.category, (200, 200, 200))
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            label_text = f"{CATEGORY_LABELS.get(det.category, det.category)} {det.confidence:.2f}"
            cv2.putText(
                output,
                label_text,
                (x1, max(15, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )
        return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Clasificar tuerca en una imagen.")
    parser.add_argument("--source",   required=True,          help="Ruta a imagen o carpeta.")
    parser.add_argument("--model",    default="best_nuts.pt", help="Ruta al modelo YOLO.")
    parser.add_argument("--conf",     type=float, default=0.40, help="Confianza mínima.")
    parser.add_argument("--imgsz",    type=int,   default=224,  help="Tamaño de inferencia.")
    parser.add_argument("--device",   default=None,            help="Ej: 'cpu', '0'.")
    parser.add_argument("--show",     action="store_true",     help="Mostrar resultado.")
    parser.add_argument("--save-dir", default="runs/nuts",     help="Carpeta de salida.")
    args = parser.parse_args()

    classifier = NutClassifier(args.model, conf=args.conf, imgsz=args.imgsz, device=args.device)
    source   = Path(args.source)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    image_paths: list[Path]
    if source.is_dir():
        image_paths = [
            p for p in source.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        ]
    else:
        image_paths = [source]

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"No pude leer: {image_path}")
            continue

        detections = classifier.detect_all(image)
        annotated  = classifier.draw(image, detections)

        if detections:
            best    = max(detections, key=lambda d: d.confidence)
            summary = f"{CATEGORY_LABELS.get(best.category, best.category)} ({best.confidence:.2f})"
        else:
            summary = "sin deteccion"

        cv2.putText(
            annotated, summary, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA,
        )

        out_path = save_dir / f"{image_path.stem}_nut{image_path.suffix}"
        cv2.imwrite(str(out_path), annotated)
        print(f"{image_path.name} -> {summary} | guardado en {out_path}")

        if args.show:
            cv2.imshow("Tuerca", annotated)
            cv2.waitKey(0)

    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
