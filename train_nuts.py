"""
train_nuts.py

Entrena un modelo YOLOv8 de CLASIFICACIÓN para tuercas métricas.

YOLO clasificación lee la estructura de carpetas directamente como clases:
    dataset/
        M3/    -> clase 0
        M4/    -> clase 1
        M5/    -> clase 2
        M7/    -> clase 3
        M9/    -> clase 4

NO necesita etiquetas ni archivos .txt. La carpeta ES el label.

Uso:
    python train_nuts.py
    python train_nuts.py --data dataset/ --epochs 50 --imgsz 224
    python train_nuts.py --data dataset/ --epochs 80 --device 0   # con GPU

El modelo entrenado queda en:
    runs/classify/tuercas/weights/best.pt

Ese archivo best.pt es el que usas en nut_belt_main.py con --model
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def split_dataset(data_dir: Path, train_ratio: float = 0.8, seed: int = 42) -> Path:
    """
    Divide las imágenes en train/ y val/ dentro de una carpeta temporal.
    YOLO clasificación necesita esta estructura:
        split/
            train/
                M3/
                M4/
                ...
            val/
                M3/
                ...
    """
    import random
    random.seed(seed)

    split_dir = data_dir.parent / "dataset_split"

    if split_dir.exists():
        print(f"[INFO] Reutilizando split existente en {split_dir}")
        return split_dir

    print(f"[INFO] Creando split train/val en {split_dir} ...")

    class_folders = [f for f in data_dir.iterdir() if f.is_dir()]

    for class_folder in class_folders:
        images = (
            list(class_folder.glob("*.png")) +
            list(class_folder.glob("*.jpg")) +
            list(class_folder.glob("*.jpeg"))
        )

        if not images:
            print(f"  [AVISO] Sin imágenes en {class_folder.name}")
            continue

        random.shuffle(images)
        split_idx  = max(1, int(len(images) * train_ratio))
        train_imgs = images[:split_idx]
        val_imgs   = images[split_idx:] if split_idx < len(images) else images[-1:]

        for subset, imgs in [("train", train_imgs), ("val", val_imgs)]:
            dest = split_dir / subset / class_folder.name
            dest.mkdir(parents=True, exist_ok=True)
            for img_path in imgs:
                shutil.copy2(img_path, dest / img_path.name)

        print(f"  {class_folder.name}: {len(train_imgs)} train / {len(val_imgs)} val")

    print(f"[INFO] Split listo en {split_dir}")
    return split_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrenar clasificador YOLO de tuercas métricas.")
    parser.add_argument(
        "--data",
        default="dataset",
        help="Carpeta raíz del dataset con subcarpetas por clase (default: dataset).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Número de épocas de entrenamiento (default: 50).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=224,
        help="Tamaño de imagen para entrenamiento (default: 224).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Tamaño de batch (default: 16).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Dispositivo: 'cpu' o '0' para GPU (default: cpu).",
    )
    parser.add_argument(
        "--base-model",
        default="yolov8n-cls.pt",
        help="Modelo base preentrenado (default: yolov8n-cls.pt).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.80,
        help="Fracción de imágenes para entrenamiento (default: 0.80).",
    )
    parser.add_argument(
        "--name",
        default="tuercas",
        help="Nombre del experimento en runs/classify/ (default: tuercas).",
    )
    args = parser.parse_args()

    data_dir = Path(args.data)
    if not data_dir.exists():
        print(f"[ERROR] Carpeta de datos no encontrada: {data_dir}")
        return

    # Verificar clases disponibles
    class_folders = [f for f in data_dir.iterdir() if f.is_dir()]
    print(f"\n[INFO] Clases encontradas ({len(class_folders)}):")
    for cf in sorted(class_folders):
        n = len(list(cf.glob("*.png")) + list(cf.glob("*.jpg")))
        print(f"  {cf.name}: {n} imágenes")

    if len(class_folders) < 2:
        print("[ERROR] Se necesitan al menos 2 clases para entrenar.")
        return

    # Crear split train/val
    split_dir = split_dataset(data_dir, train_ratio=args.train_ratio)

    # Cargar modelo base preentrenado (transfer learning)
    from ultralytics import YOLO
    print(f"\n[INFO] Cargando modelo base: {args.base_model}")
    model = YOLO(args.base_model)

    # Entrenar
    print(f"\n[INFO] Iniciando entrenamiento...")
    print(f"  Dataset : {split_dir}")
    print(f"  Épocas  : {args.epochs}")
    print(f"  Imgsz   : {args.imgsz}")
    print(f"  Batch   : {args.batch}")
    print(f"  Device  : {args.device}")
    print()

    model.train(
        data=str(split_dir),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="runs/classify",
        name=args.name,
        exist_ok=True,
        augment=True,    # augmentation activo — crucial para datasets pequeños
        patience=15,     # early stopping si no mejora en 15 épocas
        verbose=True,
    )

    best_model_path = Path("runs/classify") / args.name / "weights" / "best.pt"

    print("\n── ENTRENAMIENTO FINALIZADO ─────────────────")
    if best_model_path.exists():
        print(f"  Mejor modelo guardado en: {best_model_path}")
        print(f"\n  Para usar en el clasificador de banda:")
        print(f"  python nut_belt_main.py --model {best_model_path} --port COM5")
    else:
        print("  [AVISO] No se encontró best.pt en la ruta esperada.")
        print("  Busca el modelo en: runs/classify/")
    print("─────────────────────────────────────────────")


if __name__ == "__main__":
    main()
