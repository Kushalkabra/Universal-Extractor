import random
import shutil
from pathlib import Path


TARGET_CLASSES = {
    0: "line_items_table",
    1: "seller_block",
    2: "buyer_block",
    3: "invoice_header",
    4: "totals_block",
    5: "shipping_block",
    6: "address_block",
}

DATASETS = {
    "data/dataset_1": {
        0: 1,  # company_detail  -> seller_block
        1: 2,  # customer_detail -> buyer_block
        2: 3,  # due_date        -> invoice_header
        3: 3,  # invoice#        -> invoice_header
        4: 3,  # invoice-        -> invoice_header
        5: 5,  # shipping_detail -> shipping_block
        6: 0,  # table           -> line_items_table
        7: 4,  # table_total     -> totals_block
    },
    "data/dataset_2": {
        0: 6,  # address         -> address_block
        1: 2,  # billto          -> buyer_block
        2: 1,  # company         -> seller_block
        3: 3,  # date            -> invoice_header
        4: 3,  # invoice_number  -> invoice_header
        5: 4,  # payment_info    -> totals_block
        6: 5,  # shipto          -> shipping_block
        7: 0,  # table           -> line_items_table
        8: 4,  # total           -> totals_block
    },
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def _remap_labels(label_path: Path, class_map: dict[int, int]) -> list[str]:
    remapped: list[str] = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            src_cls = int(parts[0])
        except ValueError:
            continue
        if src_cls not in class_map:
            continue
        dst_cls = class_map[src_cls]
        remapped.append(f"{dst_cls} {' '.join(parts[1:5])}")
    return remapped


def _copy_with_labels(
    image_paths: list[Path],
    split: str,
    dataset_name: str,
    labels_dir: Path,
    class_map: dict[int, int],
    merged_root: Path,
    counters: dict[str, int],
) -> None:
    out_images = merged_root / split / "images"
    out_labels = merged_root / split / "labels"

    for img_path in image_paths:
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            counters["skipped"] += 1
            continue

        remapped = _remap_labels(label_path, class_map)
        if not remapped:
            counters["skipped"] += 1
            continue

        out_name = f"{dataset_name}_{img_path.name}"
        out_img_path = out_images / out_name
        out_lbl_path = out_labels / f"{Path(out_name).stem}.txt"

        shutil.copy2(img_path, out_img_path)
        out_lbl_path.write_text("\n".join(remapped) + "\n", encoding="utf-8")

        counters["total_merged"] += 1
        counters[split] += 1
        counters[f"dataset::{dataset_name}"] = counters.get(f"dataset::{dataset_name}", 0) + 1


def main() -> None:
    project_root = Path(__file__).resolve().parent
    merged_root = project_root / "data" / "merged_dataset"

    for split in ("train", "val"):
        (merged_root / split / "images").mkdir(parents=True, exist_ok=True)
        (merged_root / split / "labels").mkdir(parents=True, exist_ok=True)

    counters = {"total_merged": 0, "skipped": 0, "train": 0, "val": 0}

    for dataset_rel, class_map in DATASETS.items():
        dataset_root = project_root / dataset_rel
        dataset_name = dataset_root.name

        train_images = _list_images(dataset_root / "train" / "images")
        valid_images = _list_images(dataset_root / "valid" / "images")
        val_images = _list_images(dataset_root / "val" / "images")

        has_val_split = bool(valid_images or val_images)

        if not has_val_split:
            shuffled = list(train_images)
            random.seed(42)
            random.shuffle(shuffled)
            split_idx = int(len(shuffled) * 0.8)
            dataset_train = shuffled[:split_idx]
            dataset_val = shuffled[split_idx:]
            train_labels_dir = dataset_root / "train" / "labels"
            val_labels_dir = dataset_root / "train" / "labels"
        else:
            dataset_train = train_images
            dataset_val = valid_images if valid_images else val_images
            train_labels_dir = dataset_root / "train" / "labels"
            val_labels_dir = (
                dataset_root / "valid" / "labels" if valid_images else dataset_root / "val" / "labels"
            )

        _copy_with_labels(
            dataset_train,
            "train",
            dataset_name,
            train_labels_dir,
            class_map,
            merged_root,
            counters,
        )
        _copy_with_labels(
            dataset_val,
            "val",
            dataset_name,
            val_labels_dir,
            class_map,
            merged_root,
            counters,
        )

    yaml_content = "\n".join(
        [
            "path: data/merged_dataset",
            "train: train/images",
            "val: val/images",
            "nc: 7",
            "names: ['line_items_table', 'seller_block', 'buyer_block', 'invoice_header', 'totals_block', 'shipping_block', 'address_block']",
            "",
        ]
    )
    (merged_root / "data.yaml").write_text(yaml_content, encoding="utf-8")

    print("Merge Summary")
    print(f"Total images merged: {counters['total_merged']}")
    print(f"Total images skipped: {counters['skipped']}")
    print(f"Train count: {counters['train']}")
    print(f"Val count: {counters['val']}")
    print("Per-dataset contribution:")
    for dataset_rel in DATASETS:
        dataset_name = Path(dataset_rel).name
        print(f"  {dataset_name}: {counters.get(f'dataset::{dataset_name}', 0)}")


if __name__ == "__main__":
    main()
