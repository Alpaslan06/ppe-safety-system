import time
import cv2
import yaml
import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from pytorch_grad_cam import EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


class _YOLOCAMWrapper(torch.nn.Module):
    """Ultralytics YOLO modelini pytorch-grad-cam ile uyumlu tek tensör çıktılı hale getirir."""
    def __init__(self, yolo_inner_model):
        super().__init__()
        self.model = yolo_inner_model

    def forward(self, x):
        out = self.model(x)
        # YOLO çıktısı tuple dönerse ilk tensörü (ham tahmin matrisini) döndür
        return out[0] if isinstance(out, (tuple, list)) else out


class PPESafetyDetector:
    def __init__(self, model_path: str):
        with open("configs/config.yaml", "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.model_path = str(model_path)
        self.model = YOLO(self.model_path, task="detect")

        self.violation_counters = {}
        self.saved_violation_ids = set()
        Path("violations").mkdir(parents=True, exist_ok=True)

        self.is_pytorch = self.model_path.endswith(".pt")
        self.cam = None
        if self.is_pytorch:
            # Detection Head'den hemen önceki son zengin özellik bloğunu hedef alıyoruz
            inner_model = self.model.model
            target_layers = [inner_model.model[-2]]
            wrapper = _YOLOCAMWrapper(inner_model).eval()
            self.cam = EigenCAM(model=wrapper, target_layers=target_layers)

    def _apply_eigencam(self, raw_bgr: np.ndarray, annotated_bgr: np.ndarray) -> np.ndarray:
        """Ham görüntüden Eigen-CAM ısı haritası çıkarıp kutulu görüntünün üzerine bindirir."""
        if self.cam is None:
            return annotated_bgr

        # Görüntüyü modelin beklediği [1, 3, 736, 736] RGB float tensörüne hazırla
        img_resized = cv2.resize(raw_bgr, (736, 736))
        rgb_float = np.float32(img_resized[:, :, ::-1]) / 255.0
        input_tensor = torch.from_numpy(rgb_float).permute(2, 0, 1).unsqueeze(0)

        device = next(self.model.model.parameters()).device
        input_tensor = input_tensor.to(device)

        # Eigen-CAM matrisini hesapla ve orijinal çözünürlüğe büyüt
        grayscale_cam = self.cam(input_tensor=input_tensor, targets=None)[0]
        grayscale_cam = cv2.resize(grayscale_cam, (annotated_bgr.shape[1], annotated_bgr.shape[0]))

        # Isı haritasını kutulu görüntünün üzerine bindir
        annotated_rgb_float = np.float32(annotated_bgr[:, :, ::-1]) / 255.0
        cam_image_rgb = show_cam_on_image(annotated_rgb_float, grayscale_cam, use_rgb=True, image_weight=0.55)
        return cam_image_rgb[:, :, ::-1]  # Tekrar BGR'ye çevir

    def predict_image(self, image, conf: float = None, use_cam: bool = False):
        conf_val = conf if conf is not None else self.cfg["inference"]["conf"]

        # PIL Image gelirse NumPy BGR dizisine çevir
        if not isinstance(image, np.ndarray):
            raw_bgr = np.array(image)[:, :, ::-1].copy()
        else:
            raw_bgr = image.copy()

        results = self.model.predict(
            source=raw_bgr,
            conf=conf_val,
            iou=self.cfg["inference"]["iou"],
            verbose=False
        )

        annotated_bgr = results[0].plot()
        if use_cam and self.is_pytorch:
            annotated_bgr = self._apply_eigencam(raw_bgr, annotated_bgr)

        annotated_rgb = annotated_bgr[:, :, ::-1]

        detections = []
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            name = self.model.names[cls_id]
            score = float(box.conf[0])
            detections.append({"nesne": name, "guven": round(score, 2)})

        return annotated_rgb, detections

    def track_stream(self, source, conf: float = None, use_cam: bool = False):
        conf_val = conf if conf is not None else self.cfg["inference"]["conf"]
        violation_limit = self.cfg["inference"]["violation_frames"]
        violation_classes = {"no_helmet", "no_vest", "no_goggle", "no_gloves", "no_boots"}

        cap = cv2.VideoCapture(source)
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                results = self.model.track(
                    source=frame,
                    conf=conf_val,
                    iou=self.cfg["inference"]["iou"],
                    tracker=self.cfg["inference"]["tracker"],
                    persist=True,
                    verbose=False
                )

                annotated_bgr = results[0].plot()
                if use_cam and self.is_pytorch:
                    annotated_bgr = self._apply_eigencam(frame, annotated_bgr)

                active_alerts = []
                boxes = results[0].boxes

                if boxes is not None and boxes.id is not None:
                    track_ids = boxes.id.int().cpu().tolist()
                    cls_ids = boxes.cls.int().cpu().tolist()

                    for tid, cid in zip(track_ids, cls_ids):
                        cls_name = self.model.names[cid]

                        if cls_name in violation_classes:
                            self.violation_counters[tid] = self.violation_counters.get(tid, 0) + 1
                            count = self.violation_counters[tid]

                            if count >= violation_limit:
                                alert_msg = f"IHLAL [ID #{tid}]: {cls_name} ({count} kare)"
                                active_alerts.append(alert_msg)

                                cv2.putText(
                                    annotated_bgr, f"ALARM: {cls_name.upper()} (ID #{tid})",
                                    (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3
                                )

                                if tid not in self.saved_violation_ids:
                                    timestamp = int(time.time())
                                    save_path = f"violations/ihlal_id{tid}_{cls_name}_{timestamp}.jpg"
                                    cv2.imwrite(save_path, annotated_bgr)
                                    self.saved_violation_ids.add(tid)
                        else:
                            self.violation_counters[tid] = 0

                annotated_rgb = annotated_bgr[:, :, ::-1]
                yield annotated_rgb, active_alerts
        finally:
            cap.release()
