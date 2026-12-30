"""
YOLOv8 Training & Fine-Tuning Pipeline
Based on Research Paper: 'Real-time traffic accident detection using yolov8'
Published in Elsevier Transportation Research Procedia 85 (2025) 68–75
Authors: Quang Nguyen Huy Minh, Nen Nguyen Dinh, Long Viet Ho, Cuong Phan Huu

Experimental Hyperparameters:
- Models: YOLOv8n, YOLOv8s, YOLOv8m
- Batch Sizes evaluated: 16, 32, 64
- Epochs evaluated: 100, 300, 500
- Optimal Result: YOLOv8s, Batch Size = 32, Epochs = 100 (Precision = 0.792, mAP50 = 0.612, Time = 0.27 h)
- Dataset: 350 images (270 Train, 80 Validation) labeled via makesense.ai
- Classes: 0: Normal, 1: Accident
"""

import os
import time
import argparse
from pathlib import Path

def train_accident_detector(
    model_name="yolov8s.pt",
    data_yaml="dataset.yaml",
    epochs=100,
    batch_size=32,
    imgsz=640,
    device="0",  # GPU index or 'cpu'
    project="runs/accident_detection",
    name="exp_yolov8s_b32_e100"
):
    """
    Train or fine-tune YOLOv8 on traffic accident dataset as described in the research paper.
    """
    print("=" * 70)
    print("  ELSEVIER RESEARCH PAPER EXPERIMENTAL PIPELINE (SDCAT 2025)")
    print("  Real-time traffic accident detection using YOLOv8")
    print(f"  Model: {model_name} | Batch: {batch_size} | Epochs: {epochs} | ImgSz: {imgsz}")
    print("=" * 70)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] Ultralytics package is required to execute training.")
        print("Please install via: pip install ultralytics")
        return

    # Check if dataset yaml exists, otherwise generate template
    yaml_path = Path(data_yaml)
    if not yaml_path.exists():
        print(f"[INFO] Generating sample dataset configuration: {data_yaml}")
        with open(yaml_path, 'w') as f:
            f.write("""# YOLOv8 Custom Accident Dataset Configuration
# Annotated via makesense.ai (270 train images, 80 validation images)
path: ./dataset
train: images/train
val: images/val

names:
  0: Normal
  1: Accident
""")

    start_time = time.time()
    print(f"[START] Loading pre-trained weights: {model_name}...")
    model = YOLO(model_name)

    print(f"[TRAINING] Initiating model optimization on {device}...")
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device=device,
        project=project,
        name=name,
        save=True,
        plots=True,
        verbose=True
    )

    elapsed_hours = (time.time() - start_time) / 3600.0
    print("\n" + "=" * 70)
    print(f"  TRAINING COMPLETED in {elapsed_hours:.3f} hours")
    print(f"  Best Weights Saved to: {project}/{name}/weights/best.pt")
    print("=" * 70)

    # Validate model
    print("[VALIDATION] Evaluating metrics on test/val set...")
    metrics = model.val()
    print(f"  mAP50:     {metrics.box.map50:.4f}")
    print(f"  mAP50-95:  {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall:    {metrics.box.mr:.4f}")
    print("=" * 70)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train YOLOv8 for Traffic Accident Detection")
    parser.add_argument("--model", type=str, default="yolov8s.pt", help="Base model weights (yolov8n.pt, yolov8s.pt, yolov8m.pt)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs (100, 300, 500)")
    parser.add_argument("--batch", type=int, default=32, help="Batch size (16, 32, 64)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input resolution (default: 640)")
    parser.add_argument("--device", type=str, default="cpu", help="Device (0 for GPU, cpu for CPU)")
    args = parser.parse_args()

    train_accident_detector(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        device=args.device
    )
