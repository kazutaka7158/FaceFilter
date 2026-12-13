import numpy as np

BOX_FORMATS = ("xyxy", "xywh", "xyxyn", "xywhn")


def detect_faces(model,
                 imgs,
                 box_format='xyxy',
                 th=0.5):
    """Run a YOLO detector on PIL images (RGB) and keep boxes scoring >= th.

    Returns per-image lists of crops, boxes, scores and classes. Boxes are
    ints in pixels for 'xyxy'/'xywh' and floats in [0, 1] for the 'n'
    formats.
    """
    if box_format not in BOX_FORMATS:
        raise ValueError(f"box_format must be one of {BOX_FORMATS}, "
                         f"got {box_format!r}")
    total_crops = []
    total_boxes = []
    total_scores = []
    total_cls = []

    results = model.predict(imgs, conf=th, stream=False, verbose=False)

    for img, image_result in zip(imgs, results):
        crops, boxes, scores, classes = [], [], [], []
        img_h, img_w = np.array(img).shape[:2]

        normalized = box_format.endswith("n")
        xyxy = (image_result.boxes.xyxyn if normalized
                else image_result.boxes.xyxy).cpu().numpy()
        image_scores = image_result.boxes.conf.cpu().numpy()
        image_cls = image_result.boxes.cls.cpu().numpy()

        for (x1, y1, x2, y2), score, c in zip(xyxy, image_scores, image_cls):
            if score < th:
                continue
            scores.append(score)
            classes.append(c)
            if normalized:
                crops.append(img.crop([x1 * img_w, y1 * img_h,
                                       x2 * img_w, y2 * img_h]))
                box = [float(x1), float(y1), float(x2), float(y2)]
            else:
                x1, y1, x2, y2 = (round(v) for v in (x1, y1, x2, y2))
                crops.append(img.crop([x1, y1, x2, y2]))
                box = [x1, y1, x2, y2]
            if box_format.startswith("xywh"):
                box = [box[0], box[1], box[2] - box[0], box[3] - box[1]]
            boxes.append(box)

        total_crops.append(crops)
        total_boxes.append(boxes)
        total_scores.append(scores)
        total_cls.append(classes)

    return total_crops, total_boxes, total_scores, total_cls
