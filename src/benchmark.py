import os
import time
import cv2
import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
os.chdir(ROOT_DIR)

def find_real_test_image():
    # Doğrudan construction-ppe veri setinin içindeki gerçek şantiye fotoğrafını bulur
    search_paths = [
        Path("datasets") / "construction-ppe",
        Path.home() / "datasets" / "construction-ppe"
    ]
    for base in search_paths:
        if base.exists():
            images = list(base.rglob("*.jpg"))
            if images:
                return str(images[0])
    return None

def run_benchmark():
    models_to_test = {
        "YOLO26n (PyTorch)": "models/best_yolo26n.pt",
        "YOLO26n (TRT-FP16)": "models/best_yolo26n.engine",
        "YOLO26s (PyTorch)": "models/best_yolo26s.pt",
        "YOLO26s (ONNX)": "models/best_yolo26s.onnx",
        "YOLO26s (TRT-FP16)": "models/best_yolo26s.engine",
        "YOLO26s (TRT-INT8)": "models/best_yolo26s_int8.engine",
    }

    img_path = find_real_test_image()
    if not img_path:
        print("Gerçek test görseli bulunamadı! Lütfen datasets/construction-ppe klasörünü kontrol edin.")
        return

    report_lines = []
    def log_line(text=""):
        print(text)
        report_lines.append(text)

    log_line(f"Test Görseli: {img_path}")
    iterations = 100

    log_line("=" * 118)
    log_line(
        f"{'MODEL FORMATI':<20} | {'BOYUT':<8} | {'READ':<8} | {'PREPROC':<9} | "
        f"{'INFERENCE':<10} | {'POSTPROC':<9} | {'TOPLAM':<9} | {'FPS':<7} | {'mAP50-95':<8}"
    )
    log_line("=" * 118)

    for name, path in models_to_test.items():
        model_path = Path(path)
        if not model_path.exists():
            log_line(f"{name:<20} | Dosya bulunamadı: {path}")
            continue

        size_mb = f"{model_path.stat().st_size / (1024 * 1024):.1f} MB"
        model = YOLO(str(model_path), task="detect")

        # 1. GPU Warm-up
        sample_img = cv2.imread(img_path)
        for _ in range(10):
            model.predict(sample_img, verbose=False)

        # 2. Hız (Latency) Ölçümü
        read_times, pre_times, inf_times, post_times = [], [], [], []
        for _ in range(iterations):
            t0 = time.perf_counter()
            frame = cv2.imread(img_path)
            t1 = time.perf_counter()
            read_times.append((t1 - t0) * 1000)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            results = model.predict(frame, verbose=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            speed = results[0].speed
            pre_times.append(speed["preprocess"])
            inf_times.append(speed["inference"])
            post_times.append(speed["postprocess"])

        avg_read = np.mean(read_times)
        avg_pre = np.mean(pre_times)
        avg_inf = np.mean(inf_times)
        avg_post = np.mean(post_times)
        total_ms = avg_read + avg_pre + avg_inf + avg_post
        fps = 1000.0 / total_ms

        # 3. Doğruluk (mAP50-95) Ölçümü
        val_metrics = model.val(data="construction-ppe.yaml", imgsz=736, verbose=False)
        map50_95 = val_metrics.box.map

        log_line(
            f"{name:<20} | {size_mb:<8} | "
            f"{avg_read:>5.2f} ms | "
            f"{avg_pre:>6.2f} ms | "
            f"{avg_inf:>7.2f} ms | "
            f"{avg_post:>6.2f} ms | "
            f"{total_ms:>6.2f} ms | "
            f"{fps:>6.1f} | "
            f"{map50_95:>7.3f}"
        )

    log_line("=" * 118)

    Path("assets").mkdir(parents=True, exist_ok=True)
    Path("assets/benchmark_results.txt").write_text("\n".join(report_lines), encoding="utf-8")
    print("\nBenchmark sonuçları temiz bir şekilde 'assets/benchmark_results.txt' dosyasına kaydedildi.")

if __name__ == "__main__":
    run_benchmark()
