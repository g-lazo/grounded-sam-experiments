# Grounding DINO + SAM3 Pipeline — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a pipeline that uses Grounding DINO (zero-shot text-prompted detection) + SAM3 (mask refinement) to auto-annotate product images for Label Studio review.

**Architecture:** Single-file pipeline (`pipeline_gdino_sam.py`) following the same structure as the existing `pipeline_yolo_sam.py`. Grounding DINO via HF Transformers (`IDEA-Research/grounding-dino-tiny`) replaces YOLO for detection. SAM3 with box prompts refines bboxes into masks. Class is assigned from CLI arg, not from the detector. Exports Label Studio JSON + YOLO labels.

**Tech Stack:** Python 3.11, transformers (Grounding DINO + SAM3), torch, OpenCV, Pillow, numpy

**Spec:** `docs/superpowers/specs/2026-03-23-grounding-dino-sam-design.md`

---

## File Structure

- Create: `files/grounded-sam/pipeline_gdino_sam.py` — full pipeline (all components in one file)
- Create: `files/grounded-sam/setup_runpod.sh` — RunPod setup script
- Reference: `files/pipeline_yolo_sam.py` — existing pipeline to reuse patterns from

---

### Task 1: VideoFrameExtractor

Copy the frame extraction logic from the existing pipeline. This is proven code that handles blur detection and duplicate filtering.

**Files:**
- Create: `files/grounded-sam/pipeline_gdino_sam.py`
- Reference: `files/pipeline_yolo_sam.py:28-92`

- [ ] **Step 1: Create pipeline file with VideoFrameExtractor**

Copy `VideoFrameExtractor` from `files/pipeline_yolo_sam.py` (lines 28-92) into the new file, plus the `Detection` and `FrameResult` dataclasses (modified: `class_name` comes from CLI, not detector):

```python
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
```

- [ ] **Step 2: Commit**

```bash
git add files/grounded-sam/pipeline_gdino_sam.py
git commit -m "feat(gdino): add data classes and VideoFrameExtractor"
```

---

### Task 2: GroundingDINOBackend

The zero-shot detector. Uses HF Transformers API — no custom compilation needed.

**Files:**
- Modify: `files/grounded-sam/pipeline_gdino_sam.py`

- [ ] **Step 1: Add GroundingDINOBackend class**

Append after `VideoFrameExtractor`:

```python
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
```

- [ ] **Step 2: Commit**

```bash
git add files/grounded-sam/pipeline_gdino_sam.py
git commit -m "feat(gdino): add GroundingDINOBackend"
```

---

### Task 3: SAM3Backend (box-prompted)

Takes bboxes from DINO, generates masks and refined bboxes.

**Files:**
- Modify: `files/grounded-sam/pipeline_gdino_sam.py`

- [ ] **Step 1: Add SAM3Backend class**

Append after `GroundingDINOBackend`:

```python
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
```

- [ ] **Step 2: Commit**

```bash
git add files/grounded-sam/pipeline_gdino_sam.py
git commit -m "feat(gdino): add SAM3Backend with box prompts"
```

---

### Task 4: AnnotationExporter

Export results to Label Studio JSON and YOLO format. Same logic as existing pipeline.

**Files:**
- Modify: `files/grounded-sam/pipeline_gdino_sam.py`
- Reference: `files/pipeline_yolo_sam.py:211-318`

- [ ] **Step 1: Add AnnotationExporter class**

Append after `SAM3Backend`:

```python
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
```

- [ ] **Step 2: Commit**

```bash
git add files/grounded-sam/pipeline_gdino_sam.py
git commit -m "feat(gdino): add AnnotationExporter for Label Studio and YOLO"
```

---

### Task 5: Pipeline orchestration + CLI

Wire everything together with two entry points: images and video.

**Files:**
- Modify: `files/grounded-sam/pipeline_gdino_sam.py`

- [ ] **Step 1: Add pipeline functions and CLI**

Append after `AnnotationExporter`:

```python
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def run_pipeline(
    image_paths: list[str],
    prompt: str,
    class_name: str,
    output_dir: str = "./output",
    box_threshold: float = 0.3,
    text_threshold: float = 0.25,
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

        # 1. Grounding DINO: detect
        dets = dino.detect(pil_image, prompt, box_threshold, text_threshold)

        if not dets:
            results.append(FrameResult(image_path=path))
            if (i + 1) % 10 == 0:
                print(f"  [{i + 1}/{len(image_paths)}] {Path(path).name}: 0 detecciones")
            continue

        # 2. SAM3: refine with masks
        boxes = [d["bbox_xyxy"] for d in dets]
        sam_results = sam.segment_boxes(pil_image, boxes)

        # 3. Build detections with fixed class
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
        gdino_model=args.gdino_model,
        sam_model=args.sam_model,
        device=args.device,
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add files/grounded-sam/pipeline_gdino_sam.py
git commit -m "feat(gdino): add pipeline orchestration and CLI"
```

---

### Task 6: RunPod setup script

**Files:**
- Create: `files/grounded-sam/setup_runpod.sh`

- [ ] **Step 1: Create setup script**

```bash
#!/bin/bash
set -e

echo "=== Setup Pipeline Grounding DINO + SAM3 ==="
echo ""

WORKSPACE="/workspace"
cd "$WORKSPACE"

echo "[1/3] Instalando dependencias..."
pip install -q transformers torch torchvision
pip install -q opencv-python-headless Pillow numpy

echo "[2/3] Verificando archivos..."
if [ ! -f "pipeline_gdino_sam.py" ]; then
    echo "  FALTA: pipeline_gdino_sam.py"
    echo "  Sube el archivo con: scp -P <puerto> pipeline_gdino_sam.py root@<pod-ip>:/workspace/"
    exit 1
fi
echo "  pipeline_gdino_sam.py encontrado."

echo "[3/3] Verificando GPU..."
python3 -c "
import torch
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f'  GPU: {gpu_name} ({vram:.1f}GB VRAM)')
else:
    print('  ADVERTENCIA: No se detecto GPU.')
"

echo ""
echo "=== Setup completo ==="
echo ""
echo "Los modelos se descargan automaticamente en la primera ejecucion."
echo ""
echo "Ejemplo de uso:"
echo "  python3 pipeline_gdino_sam.py \\"
echo "    --image_dir ./fotos-coca \\"
echo "    --prompt 'botella de plastico' \\"
echo "    --class_name coca-cola-original-taste \\"
echo "    --output_dir ./output"
echo ""
echo "  python3 pipeline_gdino_sam.py \\"
echo "    --video ./video.mp4 \\"
echo "    --prompt 'lata de aluminio' \\"
echo "    --class_name monster-zero-ultra \\"
echo "    --output_dir ./output"
```

- [ ] **Step 2: Commit**

```bash
chmod +x files/grounded-sam/setup_runpod.sh
git add files/grounded-sam/setup_runpod.sh
git commit -m "feat(gdino): add RunPod setup script"
```

---

### Task 7: Smoke test (on RunPod)

Not automated — run manually on the GPU machine to verify end-to-end.

- [ ] **Step 1: Upload files to RunPod**

```bash
scp -P <port> files/grounded-sam/pipeline_gdino_sam.py root@<pod-ip>:/workspace/
scp -P <port> files/grounded-sam/setup_runpod.sh root@<pod-ip>:/workspace/
```

- [ ] **Step 2: Run setup**

```bash
bash setup_runpod.sh
```

- [ ] **Step 3: Test with a few images**

```bash
python3 pipeline_gdino_sam.py \
  --image_dir ./fotos-coca \
  --prompt "botella de plastico" \
  --class_name coca-cola-original-taste \
  --output_dir ./output-test
```

- [ ] **Step 4: Verify output**

Check that `output-test/label_studio_pack/tasks.json` has detections and that the YOLO labels in `output-test/labels/` look correct.
