import cv2
import numpy as np
from PIL import Image


def _deskew(gray: np.ndarray) -> np.ndarray:
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray

    all_points = np.vstack(contours)
    angle = cv2.minAreaRect(all_points)[-1]
    if angle < -45:
        angle = 90 + angle
    elif angle > 45:
        angle = angle - 90

    if abs(angle) <= 0.5:
        return gray

    h, w = gray.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        gray,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _run_pipeline(gray: np.ndarray, skip_deskew: bool, strong_table_dilation: bool) -> np.ndarray:
    if not skip_deskew:
        gray = _deskew(gray)

    denoised = cv2.fastNlMeansDenoising(gray, h=10)

    # Morphological opening: erosion then dilation (1x1, 1 iteration each).
    open_kernel = np.ones((1, 1), np.uint8)
    opened = cv2.erode(denoised, open_kernel, iterations=1)
    opened = cv2.dilate(opened, open_kernel, iterations=1)

    # Morphological closing: dilation then erosion (2x2, 1 iteration each).
    close_kernel = np.ones((2, 2), np.uint8)
    closed = cv2.dilate(opened, close_kernel, iterations=1)
    closed = cv2.erode(closed, close_kernel, iterations=1)

    if strong_table_dilation:
        table_kernel = np.ones((3, 3), np.uint8)
        closed = cv2.dilate(closed, table_kernel, iterations=2)

    return cv2.adaptiveThreshold(
        closed,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21,
        15,
    )


def preprocess_pil_image(image: Image.Image) -> Image.Image:
    rgb = image.convert("RGB")
    arr = np.array(rgb)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    thresh = _run_pipeline(gray, skip_deskew=False, strong_table_dilation=False)
    return Image.fromarray(thresh)


def preprocess_for_table(image: Image.Image) -> Image.Image:
    rgb = image.convert("RGB")
    arr = np.array(rgb)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    thresh = _run_pipeline(gray, skip_deskew=True, strong_table_dilation=True)
    return Image.fromarray(thresh)

