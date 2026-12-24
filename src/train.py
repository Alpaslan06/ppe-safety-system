import os
import shutil
import yaml
from pathlib import Path
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
os.chdir(ROOT_DIR)


def train():
    with open("configs/config.yaml", "r") as ymlfile:
        cfg = yaml.safe_load(ymlfile)


    Path(cfg["save_dir"]).mkdir(parents=True, exist_ok=True)
    base_name = Path(cfg["base_model"]).stem
    model = YOLO(cfg["base_model"])

    results = model.train(
        data = cfg["dataset"],
        epochs = cfg["train"]["epochs"],
        patience = cfg["train"]["patience"],
        imgsz = cfg["train"]["imgsz"],
        batch=cfg["train"]["batch"],
        device=cfg["train"]["device"],
        project="runs",
        name=f"safety_{base_name}",
        exist_ok=True
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    shutil.copy(best_pt, Path(cfg["save_dir"]) / f"best_{base_name}.pt")

    print(f"Eğitim bitti, best_{base_name}.pt 'models/' klasörüne kaydedildi.")

if __name__ == "__main__":
    train()