import cv2
import layoutparser as lp


def detect_invoice_layout(image_path: str):
    image = cv2.imread(image_path)

    model = lp.Detectron2LayoutModel(
        "lp://PubLayNet/faster_rcnn_R_50_FPN_3x/config",
        extra_config=["MODEL.ROI_HEADS.SCORE_THRESH_TEST", 0.5],
        label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
    )

    layout = model.detect(image)

    regions = {
        "text_blocks": [],
        "tables": [],
    }

    for block in layout:
        if block.type == "Table":
            regions["tables"].append(block.coordinates)
        else:
            regions["text_blocks"].append(block.coordinates)

    return regions

