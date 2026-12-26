"""YOLO11 adapter using the existing, unchanged best.pt weights."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .config import YOLO_WEIGHTS
from .types import FramePacket, VisionFrame, VisionObject


class VisionError(RuntimeError):
    pass


class YoloDetector:
    """Run the existing Sideswipe YOLO11s weights on one RAM frame."""

    def __init__(
        self,
        model_path: Path = YOLO_WEIGHTS,
        imgsz: int = 960,
        conf: float = 0.25,
        iou: float = 0.70,
        device: int | str | None = 0,
    ):
        if not Path(model_path).is_file():
            raise VisionError(f"weights not found: {model_path}")
        self.model_path = Path(model_path)
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.device = device
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise VisionError("ultralytics is not available in this runtime") from exc
        started = time.perf_counter()
        self.model = YOLO(str(self.model_path))
        self.model_load_ms = (time.perf_counter() - started) * 1000.0

    def infer(self, packet: FramePacket) -> VisionFrame:
        if not isinstance(packet.frame_bgr, np.ndarray):
            raise VisionError("FramePacket.frame_bgr is not a numpy array")
        started = time.perf_counter()
        results = self.model.predict(
            source=packet.frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            save=False,
            show=False,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - started) * 1000.0
        if not results:
            objects: tuple[VisionObject, ...] = ()
        else:
            result = results[0]
            names = result.names
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                objects = ()
            else:
                xyxy = boxes.xyxy.detach().cpu().numpy()
                confidences = boxes.conf.detach().cpu().numpy()
                classes = boxes.cls.detach().cpu().numpy().astype(int)
                items: list[VisionObject] = []
                for bbox, confidence, class_id in zip(xyxy, confidences, classes):
                    class_name = names[int(class_id)] if isinstance(names, dict) else names[int(class_id)]
                    items.append(
                        VisionObject(
                            class_id=int(class_id),
                            class_name=str(class_name),
                            confidence=float(confidence),
                            bbox=tuple(float(value) for value in bbox),
                        )
                    )
                objects = tuple(items)
        return VisionFrame(
            frame_index=packet.frame_index,
            timestamp_s=packet.timestamp_s,
            frame_width=packet.width,
            frame_height=packet.height,
            objects=objects,
            inference_ms=inference_ms,
            model_path=str(self.model_path),
        )
