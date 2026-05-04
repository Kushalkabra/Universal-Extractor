import os
from pathlib import Path
from typing import Dict, List

import cv2
import pypdfium2 as pdfium
from PIL import Image
from ultralytics import YOLO


def _load_yolo_model() -> YOLO:
    """
    Prefer a document-layout model and fall back to general YOLO if unavailable.
    You can override via env:
      - YOLO_LAYOUT_MODEL (default: yolov8n-doclaynet.pt)
      - YOLO_FALLBACK_MODEL (default: yolov8n.pt)
    """
    preferred_model = os.environ.get("YOLO_LAYOUT_MODEL")
    fallback_model = os.environ.get("YOLO_FALLBACK_MODEL", "yolov8n.pt")

    try:
        print(f"Loading YOLO model: {preferred_model}")
        return YOLO(preferred_model)
    except Exception as exc:
        print(
            f"Could not load document-layout model '{preferred_model}' ({exc}). "
            f"Falling back to '{fallback_model}'."
        )
        return YOLO(fallback_model)


model = _load_yolo_model()


def _run_yolo_on_cv_image(image, confidence_threshold: float) -> tuple[List[Dict], object]:
    """Detect objects on an OpenCV image and draw labels in-place."""
    results = model(image, conf=confidence_threshold, imgsz=640)
    # Retry with a softer threshold if nothing is detected.
    if not results or (len(results) > 0 and len(results[0].boxes) == 0):
        results = model(image, conf=max(0.1, confidence_threshold * 0.5), imgsz=640)
    detections: List[Dict] = []

    for result in results:
        names = result.names
        for box in result.boxes:
            confidence = float(box.conf[0].item())
            if confidence <= confidence_threshold:
                continue

            cls_id = int(box.cls[0].item())
            label = names.get(cls_id, str(cls_id))
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]

            detections.append(
                {
                    "label": label,
                    "confidence": round(confidence, 4),
                    "bbox": [x1, y1, x2, y2],
                }
            )

            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            text = f"{label}: {confidence:.2f}"
            cv2.putText(
                image,
                text,
                (x1, max(y1 - 10, 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
    return detections, image


def run_yolo_detection(
    image_path: str, output_path: str = "output.jpg", confidence_threshold: float = 0.15
) -> List[Dict]:
    """
    Run YOLO object detection on one image and save the annotated output image.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image from path: {image_path}")

    detections, annotated = _run_yolo_on_cv_image(image, confidence_threshold=confidence_threshold)
    cv2.imwrite(output_path, annotated)
    print(f"Detected objects: {len(detections)}")
    print(f"Saved detection output image to: {output_path}")
    return detections


def _render_pdf_pages(path: Path) -> List[Image.Image]:
    pdf = pdfium.PdfDocument(str(path))
    pages: List[Image.Image] = []
    try:
        for idx in range(len(pdf)):
            page = pdf[idx]
            bitmap = page.render(scale=2.0)
            pages.append(bitmap.to_pil())
    finally:
        pdf.close()
    return pages


def run_yolo_on_document(
    document_path: str,
    output_dir: str,
    confidence_threshold: float = 0.15,
) -> Dict[str, List[Dict]]:
    """
    Run YOLO detection on image or PDF pages, save annotated page images,
    and return metadata for each page.
    """
    in_path = Path(document_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    page_results: List[Dict] = []
    suffix = in_path.suffix.lower()

    if suffix == ".pdf":
        pages = _render_pdf_pages(in_path)
        for idx, pil_image in enumerate(pages, start=1):
            cv_image = cv2.cvtColor(__import__("numpy").array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
            detections, annotated = _run_yolo_on_cv_image(cv_image, confidence_threshold=confidence_threshold)
            output_path = out_dir / f"{in_path.stem}_page_{idx}_yolo.jpg"
            cv2.imwrite(str(output_path), annotated)
            page_results.append(
                {
                    "page": idx,
                    "output_image": str(output_path),
                    "detections": detections,
                    "num_detections": len(detections),
                }
            )
    else:
        image = cv2.imread(str(in_path))
        if image is None:
            raise FileNotFoundError(f"Could not load image from path: {in_path}")
        detections, annotated = _run_yolo_on_cv_image(image, confidence_threshold=confidence_threshold)
        output_path = out_dir / f"{in_path.stem}_yolo.jpg"
        cv2.imwrite(str(output_path), annotated)
        page_results.append(
            {
                "page": 1,
                "output_image": str(output_path),
                "detections": detections,
                "num_detections": len(detections),
            }
        )

    return {"pages": page_results}


def extract_regions_as_images(
    document_path: str,
    confidence_threshold: float = 0.15,
) -> Dict[str, List]:
    in_path = Path(document_path)
    suffix = in_path.suffix.lower()

    if suffix == ".pdf":
        pages = _render_pdf_pages(in_path)
        if not pages:
            return {}
        cv_image = cv2.cvtColor(__import__("numpy").array(pages[0].convert("RGB")), cv2.COLOR_RGB2BGR)
    else:
        cv_image = cv2.imread(str(in_path))
        if cv_image is None:
            raise FileNotFoundError(f"Could not load image from path: {in_path}")

    original_image = cv_image.copy()
    detections, _ = _run_yolo_on_cv_image(cv_image.copy(), confidence_threshold=confidence_threshold)

    regions: Dict[str, List] = {}
    h, w = original_image.shape[:2]
    for det in detections:
        label = str(det.get("label", "")).strip()
        bbox = det.get("bbox") or []
        if not label or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1 = max(0, min(x1, w))
        x2 = max(0, min(x2, w))
        y1 = max(0, min(y1, h))
        y2 = max(0, min(y2, h))
        if x2 <= x1 or y2 <= y1:
            continue
        crop = original_image[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        regions.setdefault(label, []).append(pil_crop)
    return regions


if __name__ == "__main__":
    detections = run_yolo_detection("sample_invoice.jpg")
    print(detections)
