"""在 Kaggle（GPU）运行：下载 YOLOv8n 预训练权重并导出 ONNX。

YOLOv8n 在 COCO 上预训练，可识别 80 类常见物体。
导出后下载 deploy_model.zip，解压到服务器项目根目录即可部署。
如需微调自己的数据集，见 README 的训练说明。
"""
import shutil, os

# !pip install -q ultralytics   # Kaggle 中先运行这一行
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
metrics = model.val()  # 在 COCO 验证集上评估，记录 mAP
print("mAP50-95:", metrics.box.map)
print("mAP50:", metrics.box.map50)

os.makedirs("deploy_model", exist_ok=True)
model.export(format="onnx", imgsz=640, opset=17, simplify=True)
shutil.move("yolov8n.onnx", "deploy_model/yolov8n.onnx")
shutil.make_archive("deploy_model", "zip", ".", "deploy_model")
print("打包完成 MB:", round(os.path.getsize("deploy_model.zip") / 1e6, 1))
