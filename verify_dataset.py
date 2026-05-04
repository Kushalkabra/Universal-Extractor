import random
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def _list_labels(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".txt"])


def _check_pairs(images: list[Path], labels: list[Path], split: str) -> bool:
    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = sorted(image_stems - label_stems)
    missing_images = sorted(label_stems - image_stems)

    ok = True
    if missing_labels:
        ok = False
        print(f"[{split}] Missing labels for images:")
        for stem in missing_labels:
            print(f"  - {stem}")
    if missing_images:
        ok = False
        print(f"[{split}] Missing images for labels:")
        for stem in missing_images:
            print(f"  - {stem}")
    return ok


def _validate_label_file(path: Path) -> tuple[bool, str]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return False, "empty label file"

    for idx, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) != 5:
            return False, f"line {idx}: expected 5 values, got {len(parts)}"

        try:
            cls_id = int(parts[0])
        except ValueError:
            return False, f"line {idx}: class id is not an integer"

        if not 0 <= cls_id <= 6:
            return False, f"line {idx}: class id {cls_id} out of range [0, 6]"

        for pos, token in enumerate(parts[1:], start=2):
            try:
                val = float(token)
            except ValueError:
                return False, f"line {idx}: value {pos} is not a float"
            if not 0.0 <= val <= 1.0:
                return False, f"line {idx}: value {pos}={val} out of range [0.0, 1.0]"

    return True, "ok"


def main() -> None:
    project_root = Path(__file__).resolve().parent
    merged_root = project_root / "data" / "merged_dataset"

    train_images_dir = merged_root / "train" / "images"
    val_images_dir = merged_root / "val" / "images"
    train_labels_dir = merged_root / "train" / "labels"
    val_labels_dir = merged_root / "val" / "labels"

    issues_found = False

    train_images = _list_images(train_images_dir)
    val_images = _list_images(val_images_dir)
    train_labels = _list_labels(train_labels_dir)
    val_labels = _list_labels(val_labels_dir)

    if not train_images_dir.exists() or not train_images:
        issues_found = True
        print("FAIL: data/merged_dataset/train/images/ missing or empty")
    else:
        print("PASS: train/images exists and is non-empty")

    if not val_images_dir.exists() or not val_images:
        issues_found = True
        print("FAIL: data/merged_dataset/val/images/ missing or empty")
    else:
        print("PASS: val/images exists and is non-empty")

    print(f"Train images: {len(train_images)}")
    print(f"Train labels: {len(train_labels)}")
    print(f"Val images: {len(val_images)}")
    print(f"Val labels: {len(val_labels)}")

    train_pairs_ok = _check_pairs(train_images, train_labels, "train")
    val_pairs_ok = _check_pairs(val_images, val_labels, "val")
    if not (train_pairs_ok and val_pairs_ok):
        issues_found = True

    all_labels = train_labels + val_labels
    sample_size = min(5, len(all_labels))
    random.seed(42)
    sampled = random.sample(all_labels, sample_size) if sample_size > 0 else []

    for label_file in sampled:
        ok, detail = _validate_label_file(label_file)
        verdict = "PASS" if ok else "FAIL"
        print(f"{verdict}: {label_file} ({detail})")
        if not ok:
            issues_found = True

    if issues_found:
        print("ISSUES FOUND")
    else:
        print("READY TO TRAIN")


if __name__ == "__main__":
    main()
