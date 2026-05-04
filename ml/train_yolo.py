import argparse
from pathlib import Path

from ultralytics import YOLO

def train_custom_yolo(
    data_yaml: str,
    base_model: str = "yolov8n.pt",
    epochs: int = 100,
    img_size: int = 640,
    batch_size: int = 16,
    workers: int = 8,
    device: str = "",
    project: str = "runs/detect",
    name: str = "train",
):
    """
    Train a custom YOLO model using the specified base model and dataset configuration.
    """
    data_path = Path(data_yaml)
    if not data_path.exists():
        raise FileNotFoundError(f"Configuration file {data_yaml} not found. Please provide a valid dataset.")

    print(f"Loading base model: {base_model}")
    model = YOLO(base_model)

    print(f"Starting training for {epochs} epochs on dataset: {data_yaml}")
    results = model.train(
        data=str(data_path.absolute()),
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        workers=workers,
        device=device,
        project=project,
        name=name,
    )
    
    print(f"Training completed. Model saved at: {project}/{name}")
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a custom YOLO model.")
    parser.add_argument("--data", type=str, default="data/yolo_dataset/data.yaml", help="Path to data.yaml file")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Base model to use (e.g., yolov8n.pt, yolov8s.pt)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--img-size", type=int, default=640, help="Image size for training")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--workers", type=int, default=8,
                        help="Number of dataloader workers")
    parser.add_argument("--device", type=str, default="", help="Device to use for training (e.g., '0' for GPU, 'cpu')")
    parser.add_argument("--project", type=str, default="runs/detect", help="Project directory for saving results")
    parser.add_argument("--name", type=str, default="custom_train", help="Name of the training run")

    args = parser.parse_args()

    train_custom_yolo(
        data_yaml=args.data,
        base_model=args.model,
        epochs=args.epochs,
        img_size=args.img_size,
        batch_size=args.batch,
        workers=args.workers,
        device=args.device,
        project=args.project,
        name=args.name,
    )
