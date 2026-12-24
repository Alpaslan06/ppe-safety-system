import os
import shutil
import yaml
from pathlib import Path
from ultralytics import YOLO

# Kök dizin
ROOT_DIR = Path(__file__).resolve().parent.parent
os.chdir(ROOT_DIR)

def export_models():
    with open("configs/config.yaml", "r", encoding="utf-8") as yaml_file:
        cfg = yaml.safe_load(yaml_file)

    pt_models = [
        Path(cfg["save_dir"]) / "best_yolo26n.pt",
        Path(cfg["save_dir"]) / "best_yolo26s.pt"
    ]

    # 1. Her iki model için ONNX ve TensorRT FP16 üret
    for pt_path in pt_models:
        if not pt_path.exists():
            continue
        model = YOLO(pt_path)
        model.export(format="onnx", imgsz=cfg["train"]["imgsz"])
        print(f"{pt_path} onnx exported")

        try:
            model.export(format="engine", imgsz=cfg["train"]["imgsz"], half=True)
            print(f"{pt_path} TensorRT FP16 exported.")
        except Exception as e:
            print(f"TensorRT export failed: {e}")

    # 2. Şampiyon model (yolo26s) için ekstra TensorRT INT8 üret
    s_pt = Path(cfg["save_dir"]) / "best_yolo26s.pt"
    if s_pt.exists():
        int8_pt = Path(cfg["save_dir"]) / "best_yolo26s_int8.pt"
        shutil.copy(s_pt, int8_pt)  # Kopyasını al ki doğrudan best_yolo26s_int8.engine üretsin!
        try:
            model_int8 = YOLO(int8_pt)
            model_int8.export(format="engine", imgsz=cfg["train"]["imgsz"], int8=True, data=cfg["dataset"])
            print("TensorRT INT8 exported: models/best_yolo26s_int8.engine")
        except Exception as e:
            print(f"TensorRT INT8 export failed: {e}")
        finally:
            int8_pt.unlink(missing_ok=True)  # Geçici .pt kopyasını temizle

if __name__ == "__main__":
    export_models()
