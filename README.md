# 目标检测系统（YOLOv8 + ONNX）

上传一张图片，系统检测其中的物体（人、车、动物、日常用品等 COCO 80 类），
在图上框出位置并标注类别与置信度。

## 技术要点

- 模型：YOLOv8n（COCO 预训练），导出为 ONNX 后用 ONNX Runtime 推理，
  服务器无需安装 PyTorch，2 核 2G 云服务器即可运行。
- 后处理手写实现：letterbox 预处理坐标还原、置信度过滤、
  按类别的非极大值抑制（NMS），见 `src/detect.py`。
- 服务：Python 标准库 HTTP 服务 + 前端上传页面，端口 8001。

## 快速开始

```bash
pip install -r requirements.txt
# 将 deploy_model/yolov8n.onnx 放到项目根目录（导出方法见下）
python3 app.py
# 打开 http://127.0.0.1:8001/ 上传图片检测
```

## 模型导出（Kaggle / GPU 环境）

```bash
pip install ultralytics
python3 export_onnx.py   # 含 COCO 验证集评估，输出 mAP
```

## 微调自己的数据集（进阶）

准备 YOLO 格式标注数据（图片 + 每张图一个 txt 标注，
每行 `类别 cx cy w h`，坐标归一化），然后：

```python
from ultralytics import YOLO
model = YOLO("yolov8n.pt")
model.train(data="dataset.yaml", epochs=50, imgsz=640)
```

## 已知局限

- 预训练模型对 COCO 之外的类别无识别能力，微调后可扩展。
- 小目标、遮挡严重的物体容易漏检；置信度阈值 0.35 为经验值，
  可按场景调整（`src/detect.py` 的 `conf_thresh`）。
- CPU 推理单图约数百毫秒，高并发场景需 GPU 或模型量化。

## 后续计划

- [ ] 在自定义数据集上微调并对比 mAP
- [ ] 模型 INT8 量化加速
- [ ] 视频流实时检测
- [ ] Docker 一键部署
