import os
import json
import cv2
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Detection:
    class_name: str
    confidence: float
    bbox_xyxy: list[float]
    refined_bbox: Optional[list[float]] = None
    mask: Optional[np.ndarray] = None


@dataclass
class FrameResult:
    image_path: str
    detections: list[Detection] = field(default_factory=list)


class VideoFrameExtractor:
    """Extract non-blurry, non-duplicate frames from video."""

    def __init__(self, output_dir: str, frame_interval: float = 0.5, blur_threshold: float = 100.0):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frame_interval = frame_interval
        self.blur_threshold = blur_threshold

    def _is_blurry(self, frame: np.ndarray) -> bool:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.Laplacian(gray, cv2.CV_64F).var() < self.blur_threshold

    def _frames_are_similar(self, a: np.ndarray, b: np.ndarray, threshold: float = 0.95) -> bool:
        gray_a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        gray_b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        hist_a = cv2.calcHist([gray_a], [0], None, [256], [0, 256])
        hist_b = cv2.calcHist([gray_b], [0], None, [256], [0, 256])
        cv2.normalize(hist_a, hist_a)
        cv2.normalize(hist_b, hist_b)
        return cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL) > threshold

    def extract(self, video_path: str) -> list[str]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir el video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_skip = max(1, int(fps * self.frame_interval))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        saved_paths, last_saved, frame_idx, saved_count = [], None, 0, 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_skip != 0:
                frame_idx += 1
                continue
            if self._is_blurry(frame):
                frame_idx += 1
                continue
            if last_saved is not None and self._frames_are_similar(frame, last_saved):
                frame_idx += 1
                continue

            filepath = self.output_dir / f"frame_{saved_count:05d}.jpg"
            cv2.imwrite(str(filepath), frame)
            saved_paths.append(str(filepath))
            last_saved = frame.copy()
            saved_count += 1
            frame_idx += 1

        cap.release()
        print(f"Video: {total_frames} frames totales, {saved_count} frames utiles extraidos")
        return saved_paths


class GroundingDINOBackend:
    """Zero-shot object detection with text prompts."""

    def __init__(self, model_name: str = "IDEA-Research/grounding-dino-tiny", device: str = "cuda"):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_name).to(device)
        self.model.eval()

    def detect(
        self,
        pil_image,
        prompt: str,
        box_threshold: float = 0.3,
        text_threshold: float = 0.25,
    ) -> list[dict]:
        """
        Detect objects matching the text prompt.
        Returns list of {"bbox_xyxy": [x1,y1,x2,y2], "score": float}.
        """
        import torch

        inputs = self.processor(
            images=pil_image,
            text=prompt,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        target_sizes = torch.tensor([[pil_image.height, pil_image.width]])
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            input_ids=inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=target_sizes,
        )[0]

        detections = []
        for box, score in zip(results["boxes"], results["scores"]):
            detections.append({
                "bbox_xyxy": [round(c, 2) for c in box.tolist()],
                "score": round(score.item(), 4),
            })

        return detections


class SAM3Backend:
    """SAM3 segmentation with bounding box prompts."""

    def __init__(self, model_name: str = "facebook/sam3", device: str = "cuda"):
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor
        self.device = device
        self.model = Sam3TrackerModel.from_pretrained(model_name).to(device)
        self.processor = Sam3TrackerProcessor.from_pretrained(model_name)
        self.model.eval()

    def segment_boxes(self, pil_image, boxes_xyxy: list[list[float]]) -> list[dict]:
        """
        Segment objects from bounding box prompts.
        Returns list of {"refined_bbox": [x1,y1,x2,y2], "mask": ndarray}.
        """
        import torch

        if not boxes_xyxy:
            return []

        inputs = self.processor(
            images=pil_image,
            input_boxes=[boxes_xyxy],
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs, multimask_output=False)

        masks = self.processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
        )[0]  # (num_boxes, 1, H, W)

        results = []
        for i in range(masks.shape[0]):
            mask = masks[i, 0].numpy().astype(bool)
            ys, xs = np.where(mask)

            if len(xs) == 0:
                refined_bbox = boxes_xyxy[i]
            else:
                refined_bbox = [float(xs.min()), float(ys.min()),
                                float(xs.max()), float(ys.max())]

            results.append({
                "refined_bbox": refined_bbox,
                "mask": mask,
            })

        return results


class AnnotationExporter:

    @staticmethod
    def to_yolo_format(results: list[FrameResult], output_dir: str, class_id: int = 0):
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        for result in results:
            image = cv2.imread(result.image_path)
            h, w = image.shape[:2]
            image_name = Path(result.image_path).stem

            lines = []
            for det in result.detections:
                bbox = det.refined_bbox if det.refined_bbox else det.bbox_xyxy
                x1, y1, x2, y2 = bbox
                cx = ((x1 + x2) / 2) / w
                cy = ((y1 + y2) / 2) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

            (output_path / f"{image_name}.txt").write_text("\n".join(lines))

    @staticmethod
    def to_label_studio_pack(results: list[FrameResult], output_dir: str):
        import shutil

        pack_dir = Path(output_dir) / "label_studio_pack"
        images_dir = pack_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        tasks_local = []
        tasks_upload = []

        for result in results:
            src = Path(result.image_path)
            dst = images_dir / src.name
            if src != dst:
                shutil.copy2(str(src), str(dst))

            image = cv2.imread(result.image_path)
            h, w = image.shape[:2]

            annotations = []
            for idx, det in enumerate(result.detections):
                bbox = det.refined_bbox if det.refined_bbox else det.bbox_xyxy
                x1, y1, x2, y2 = bbox
                annotations.append({
                    "id": f"{src.stem}_{idx}",
                    "type": "rectanglelabels",
                    "from_name": "label",
                    "to_name": "image",
                    "value": {
                        "x": (x1 / w) * 100,
                        "y": (y1 / h) * 100,
                        "width": ((x2 - x1) / w) * 100,
                        "height": ((y2 - y1) / h) * 100,
                        "rectanglelabels": [det.class_name],
                    },
                    "score": det.confidence,
                })

            prediction = [{"result": annotations}]
            tasks_local.append({
                "data": {"image": f"/data/local-files/?d=images/{src.name}"},
                "predictions": prediction,
            })
            tasks_upload.append({
                "data": {"image": src.name},
                "predictions": prediction,
            })

        (pack_dir / "tasks.json").write_text(json.dumps(tasks_local, indent=2))
        (pack_dir / "tasks_upload.json").write_text(json.dumps(tasks_upload, indent=2))
        print(f"Pack exportado en: {pack_dir}")
        print(f"  {len(results)} imagenes, {sum(len(r.detections) for r in results)} detecciones")
