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

        target_sizes = torch.tensor([[pil_image.height, pil_image.width]]).to(self.device)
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
            if image is None:
                raise ValueError(f"No se pudo leer la imagen: {result.image_path}")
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
            if image is None:
                raise ValueError(f"No se pudo leer la imagen: {result.image_path}")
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


def nms(detections: list[dict], iou_threshold: float = 0.5) -> list[dict]:
    """Non-Maximum Suppression: merge overlapping bboxes, keep highest score."""
    if not detections:
        return []

    boxes = np.array([d["bbox_xyxy"] for d in detections])
    scores = np.array([d["score"] for d in detections])

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)

        remaining = np.where(iou <= iou_threshold)[0]
        order = order[remaining + 1]

    return [detections[i] for i in keep]


def filter_by_size(detections: list[dict], img_w: int, img_h: int,
                   min_ratio: float = 0.02, max_ratio: float = 0.7) -> list[dict]:
    """Discard bboxes that are too small or too large relative to image."""
    img_area = img_w * img_h
    filtered = []
    for d in detections:
        x1, y1, x2, y2 = d["bbox_xyxy"]
        box_area = (x2 - x1) * (y2 - y1)
        ratio = box_area / img_area
        if min_ratio <= ratio <= max_ratio:
            filtered.append(d)
    return filtered


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def run_pipeline(
    image_paths: list[str],
    prompt: str,
    class_name: str,
    output_dir: str = "./output",
    box_threshold: float = 0.3,
    text_threshold: float = 0.25,
    nms_threshold: float = 0.5,
    min_box_ratio: float = 0.03,
    max_box_ratio: float = 0.85,
    top_k: int = 1,
    crop_side: str = "none",
    crop_pct: float = 0.5,
    gdino_model: str = "IDEA-Research/grounding-dino-tiny",
    sam_model: str = "facebook/sam3",
    device: str = "cuda",
):
    from PIL import Image as PILImage

    output_base = Path(output_dir)
    labels_dir = output_base / "labels"

    print(f"Cargando Grounding DINO ({gdino_model})...")
    dino = GroundingDINOBackend(model_name=gdino_model, device=device)

    print(f"Cargando SAM3 ({sam_model})...")
    sam = SAM3Backend(model_name=sam_model, device=device)

    results = []
    for i, path in enumerate(image_paths):
        pil_image = PILImage.open(path).convert("RGB")
        orig_w, orig_h = pil_image.size

        # 0. Crop sides if requested (keep specified sides, cut the rest)
        # crop_side="left,top" with crop_pct=0.5 keeps left 50% and top 50%
        x1, y1, x2, y2 = 0, 0, orig_w, orig_h
        if crop_side != "none":
            sides = [s.strip() for s in crop_side.split(",")]
            if "left" in sides:
                x2 = int(orig_w * crop_pct)
            if "right" in sides:
                x1 = int(orig_w * (1 - crop_pct))
            if "top" in sides:
                y2 = int(orig_h * crop_pct)
            if "bottom" in sides:
                y1 = int(orig_h * (1 - crop_pct))
            cropped = pil_image.crop((x1, y1, x2, y2))
        else:
            cropped = pil_image

        # 1. Grounding DINO: detect on cropped image
        dets = dino.detect(cropped, prompt, box_threshold, text_threshold)

        # Remap bboxes back to original image coords
        if crop_side != "none":
            for d in dets:
                d["bbox_xyxy"] = [
                    d["bbox_xyxy"][0] + x1,
                    d["bbox_xyxy"][1] + y1,
                    d["bbox_xyxy"][2] + x1,
                    d["bbox_xyxy"][3] + y1,
                ]

        # 2. Filter: NMS + size filter + top-k
        w, h = orig_w, orig_h
        dets = nms(dets, iou_threshold=nms_threshold)
        dets = filter_by_size(dets, w, h, min_ratio=min_box_ratio, max_ratio=max_box_ratio)
        dets = sorted(dets, key=lambda d: -d["score"])[:top_k]

        if not dets:
            results.append(FrameResult(image_path=path))
            if (i + 1) % 10 == 0:
                print(f"  [{i + 1}/{len(image_paths)}] {Path(path).name}: 0 detecciones")
            continue

        # 3. SAM3: refine with masks
        boxes = [d["bbox_xyxy"] for d in dets]
        sam_results = sam.segment_boxes(pil_image, boxes)

        # 4. Build detections with fixed class
        frame = FrameResult(image_path=path)
        for det, sam_res in zip(dets, sam_results):
            frame.detections.append(Detection(
                class_name=class_name,
                confidence=det["score"],
                bbox_xyxy=det["bbox_xyxy"],
                refined_bbox=sam_res["refined_bbox"],
                mask=sam_res["mask"],
            ))
        results.append(frame)

        if (i + 1) % 10 == 0:
            total_dets = sum(len(r.detections) for r in results)
            print(f"  [{i + 1}/{len(image_paths)}] {total_dets} detecciones acumuladas")

    print(f"\n=== Exportando ===")
    exporter = AnnotationExporter()
    exporter.to_yolo_format(results, str(labels_dir))
    exporter.to_label_studio_pack(results, str(output_base))

    total_dets = sum(len(r.detections) for r in results)
    imgs_with_dets = sum(1 for r in results if r.detections)
    print(f"\nResultados en: {output_base}")
    print(f"  Imagenes procesadas: {len(results)}")
    print(f"  Imagenes con detecciones: {imgs_with_dets}")
    print(f"  Total detecciones: {total_dets}")
    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Pipeline Grounding DINO + SAM3")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image_dir", help="Carpeta con imagenes")
    group.add_argument("--video", help="Ruta al video")

    parser.add_argument("--prompt", required=True, help="Prompt para Grounding DINO (ej: 'botella de plastico')")
    parser.add_argument("--class_name", required=True, help="Clase a asignar (ej: coca-cola-original-taste)")
    parser.add_argument("--output_dir", default="./output")
    parser.add_argument("--box_threshold", type=float, default=0.3)
    parser.add_argument("--text_threshold", type=float, default=0.25)
    parser.add_argument("--nms_threshold", type=float, default=0.5, help="IoU threshold para NMS")
    parser.add_argument("--min_box_ratio", type=float, default=0.03, help="Min bbox area ratio vs imagen")
    parser.add_argument("--max_box_ratio", type=float, default=0.85, help="Max bbox area ratio vs imagen")
    parser.add_argument("--top_k", type=int, default=1, help="Max detecciones por imagen (default: 1)")
    parser.add_argument("--crop_side", default="none", help="Lados a mantener: left,right,top,bottom (ej: 'left' o 'left,top')")
    parser.add_argument("--crop_pct", type=float, default=0.5, help="Porcentaje a mantener por lado (default: 0.5)")
    parser.add_argument("--frame_interval", type=float, default=0.5)
    parser.add_argument("--gdino_model", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--sam_model", default="facebook/sam3")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    # Resolve image paths
    if args.video:
        print("=== Extrayendo frames del video ===")
        frames_dir = Path(args.output_dir) / "frames"
        extractor = VideoFrameExtractor(str(frames_dir), frame_interval=args.frame_interval)
        image_paths = extractor.extract(args.video)
        if not image_paths:
            print("No se extrajeron frames utiles del video")
            return
    else:
        image_paths = sorted([
            str(p) for p in Path(args.image_dir).iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ])
        if not image_paths:
            print(f"No se encontraron imagenes en {args.image_dir}")
            return

    print(f"\n=== Procesando {len(image_paths)} imagenes ===")
    print(f"  Prompt: '{args.prompt}'")
    print(f"  Clase: {args.class_name}")
    print(f"  Thresholds: box={args.box_threshold}, text={args.text_threshold}")

    run_pipeline(
        image_paths=image_paths,
        prompt=args.prompt,
        class_name=args.class_name,
        output_dir=args.output_dir,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        nms_threshold=args.nms_threshold,
        min_box_ratio=args.min_box_ratio,
        max_box_ratio=args.max_box_ratio,
        top_k=args.top_k,
        crop_side=args.crop_side,
        crop_pct=args.crop_pct,
        gdino_model=args.gdino_model,
        sam_model=args.sam_model,
        device=args.device,
    )


if __name__ == "__main__":
    main()
