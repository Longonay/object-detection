"""YOLOv8 ONNX 推理：预处理、后处理（置信度过滤 + NMS）、画框。

不依赖 PyTorch，服务器只装 onnxruntime + Pillow + numpy 即可运行。
"""
import numpy as np
from PIL import Image, ImageDraw

COCO_NAMES = ["person", "bicycle", "car", "motorcycle", "airplane", "bus",
              "train", "truck", "boat", "traffic light", "fire hydrant",
              "stop sign", "parking meter", "bench", "bird", "cat", "dog",
              "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
              "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
              "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket",
              "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
              "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
              "hot dog", "pizza", "donut", "cake", "chair", "couch",
              "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
              "mouse", "remote", "keyboard", "cell phone", "microwave",
              "oven", "toaster", "sink", "refrigerator", "book", "clock",
              "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]

INPUT_SIZE = 640


def preprocess(img):
    """等比缩放并填充到 640x640（letterbox），返回输入张量和还原参数。"""
    w, h = img.size
    scale = min(INPUT_SIZE / w, INPUT_SIZE / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = img.resize((nw, nh))
    canvas = Image.new("RGB", (INPUT_SIZE, INPUT_SIZE), (114, 114, 114))
    pad_x, pad_y = (INPUT_SIZE - nw) // 2, (INPUT_SIZE - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = arr.transpose(2, 0, 1)[None]
    return tensor, scale, pad_x, pad_y


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def nms(boxes, scores, iou_thresh=0.45):
    order = scores.argsort()[::-1]
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        order = np.array([j for j in order[1:]
                          if iou(boxes[i], boxes[j]) < iou_thresh])
    return keep


def detect(sess, img, conf_thresh=0.35):
    """对 PIL 图像做目标检测，返回 [{label, confidence, box}]，box 为原图坐标。"""
    tensor, scale, pad_x, pad_y = preprocess(img)
    out = sess.run(None, {sess.get_inputs()[0].name: tensor})[0]
    preds = out[0].T  # (8400, 84)：cx, cy, w, h + 80 类分数
    class_scores = preds[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    confidences = class_scores.max(axis=1)
    mask = confidences > conf_thresh
    preds, class_ids, confidences = preds[mask], class_ids[mask], confidences[mask]
    if len(preds) == 0:
        return []
    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    boxes = np.stack([(cx - w / 2 - pad_x) / scale, (cy - h / 2 - pad_y) / scale,
                      (cx + w / 2 - pad_x) / scale, (cy + h / 2 - pad_y) / scale],
                     axis=1)
    results = []
    for cls in np.unique(class_ids):
        idx = np.where(class_ids == cls)[0]
        for k in nms(boxes[idx], confidences[idx]):
            i = idx[k]
            results.append({"label": COCO_NAMES[int(cls)],
                            "confidence": round(float(confidences[i]), 3),
                            "box": [round(float(v), 1) for v in boxes[i]]})
    return sorted(results, key=lambda r: -r["confidence"])


def draw_boxes(img, detections):
    img = img.copy()
    draw = ImageDraw.Draw(img)
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        draw.rectangle([x1, y1, x2, y2], outline=(0, 201, 167), width=3)
        draw.text((x1 + 4, max(0, y1 - 18)),
                  f"{d['label']} {d['confidence']:.0%}", fill=(0, 201, 167))
    return img
