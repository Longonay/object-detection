"""目标检测演示服务：上传图片 -> YOLOv8 ONNX 推理 -> 返回标注图与检测列表。

启动：python3 app.py，打开 http://127.0.0.1:8001/
模型文件放在 deploy_model/yolov8n.onnx（由 export_onnx.py 在 Kaggle 导出）。
"""
import base64, io, json, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from PIL import Image
from src.detect import detect, draw_boxes

_sess = None
if os.path.exists("deploy_model/yolov8n.onnx"):
    import onnxruntime as ort
    _sess = ort.InferenceSession("deploy_model/yolov8n.onnx",
                                 providers=["CPUExecutionProvider"])

HTML = open("src/index.html", encoding="utf-8").read()


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = HTML.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        if _sess is None:
            payload = {"error": "模型文件未就绪：请先按 README 导出 yolov8n.onnx"}
        else:
            try:
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                detections = detect(_sess, img)
                annotated = draw_boxes(img, detections)
                buf = io.BytesIO()
                annotated.save(buf, format="JPEG", quality=88)
                payload = {"detections": detections,
                           "image": "data:image/jpeg;base64,"
                                    + base64.b64encode(buf.getvalue()).decode()}
            except Exception as e:
                payload = {"error": f"图片处理失败：{e}"}
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    print("已启动，端口 8001，模型:", "YOLOv8 ONNX" if _sess else "未就绪")
    ThreadingHTTPServer(("0.0.0.0", 8001), H).serve_forever()
