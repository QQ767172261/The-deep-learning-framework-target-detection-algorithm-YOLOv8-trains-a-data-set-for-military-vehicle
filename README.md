深度学习框架目标检测算法YOLOv8训练一个针对军事军用车辆检测的数据集  军事车辆检测数据集的训练及应用 一类别vehicle
@[toc]
以下文字及代码仅供参考和学习使用。
YOLOv8训练一个针对军事军用车辆检测的数据集，

**Yolo格式 以划分 可直接训练 7000多张。vehicle 类别**

我们将按照以下步骤进行：数据集准备与预处理、创建`data.yaml`文件、环境搭建、模型训练、推理与部署、性能评估以及模型导出。以下是每个步骤的详细指南和代码示例呢仅供参考学习使用。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d3a5b62b04f9490b88f6bea21436d91f.jpeg)

### 1. 数据集准备与预处理

假设你的数据集已经按照以下结构组织，并且已经划分好：

```
military_vehicle_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

确保所有的图像文件和对应的YOLO格式标签文件（`.txt`）都已正确命名并放置在相应的目录中。

### 2. 创建 `data.yaml` 文件

在项目根目录下创建一个 `data.yaml` 文件，用于定义数据集路径、类别数量及名称等信息。内容如下：![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/42771b7482d140c482b681a3d252134f.jpeg)


```yaml
train: ./military_vehicle_dataset/images/train
val: ./military_vehicle_dataset/images/val
test: ./military_vehicle_dataset/images/test

nc: 1 # 类别数量
names: ['vehicle'] # 类别名称
```

### 3. 环境搭建

安装必要的依赖库，特别是Ultralytics YOLOv8：

```bash
pip install ultralytics
```

### 4. 模型训练

加载YOLOv8并使用上面创建的`data.yaml`进行模型训练。下面是一个简单的Python脚本示例：![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7f8578c33c524de0829daa4a5f0efb69.jpeg)


```python
from ultralytics import YOLO

# 加载YOLOv8模型，可以选择不同尺寸如'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (extra-large)
model = YOLO('yolov8n.yaml')  # 或者直接加载预训练模型例如 'yolov8n.pt'

# 开始训练
results = model.train(data='path/to/data.yaml', epochs=100, imgsz=640, batch=16)

# 注意：可以根据需要调整参数，比如增加epoch数量、修改学习率等
```

### 5. 推理与部署

完成训练后，可以使用模型对新的图像或视频流进行推理。下面是一个简单的推理示例：

```python
import cv2

def detect_military_vehicles(image_path):
    # 读取图像
    img = cv2.imread(image_path)
    
    # 使用模型进行预测
    results = model(img)  # 返回的结果包含边界框、置信度等信息
    
    for result in results:
        boxes = result.boxes  # 获取所有检测到的对象的边界框
        for box in boxes:
            x1, y1, x2, y2, confidence, class_id = box.xyxy.tolist() + [box.conf.item(), int(box.cls.item())]
            label = model.names[class_id]  # 根据class_id获取类别名称
            
            print(f"Detected {label} at ({x1}, {y1}) - ({x2}, {y2}), Confidence: {confidence}")
            
            # 在原图上绘制边界框和标签
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(img, f'{label}: {confidence:.2f}', (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
    
    # 显示结果图像
    cv2.imshow('Military Vehicle Detection', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
```

对于实时视频流，你可以类似地读取帧并进行预测：
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d0632ef8d1694c75b62d79d9a379f899.png)

```python
cap = cv2.VideoCapture('video.mp4')  # 或者使用数字索引如0来捕获摄像头视频流

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # 使用模型进行预测
    results = model(frame)
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2, confidence, class_id = box.xyxy.tolist() + [box.conf.item(), int(box.cls.item())]
            label = model.names[class_id]
            
            # 绘制边界框和标签
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(frame, f'{label}: {confidence:.2f}', (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
    
    # 显示帧
    cv2.imshow('Military Vehicle Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### 6. 性能评估

使用验证集评估模型性能：

```bash
yolo task=detect mode=val model=path/to/best.pt data=path/to/data.yaml
```

### 7. 模型导出

如果你想将模型导出为其他格式（如ONNX），以便于部署在不同的环境中，可以使用以下命令：

```bash
yolo export model=path/to/best.pt format=onnx
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2ad8b5b4ae7343cfa1f47d005a5d1a65.png)


基于训练好的 **YOLOv8 权重文件（如 best.pt）** 建立一个 **军用车辆检测系统**，同学你需要完成以下几个核心步骤：

---

## ✅ 一、系统目标

构建一个可以接收图像或视频输入，使用训练好的 YOLOv8 模型进行推理，并输出军用车辆（`vehicle` 类别）的边界框和置信度的检测系统。

---

## ✅ 二、准备工作

### 1. 安装依赖

确保你已经安装了 `ultralytics` 和 OpenCV 等必要库：

```bash
pip install ultralytics opencv-python flask  # Flask用于Web部署可选
```

---

## ✅ 三、加载模型并实现推理功能

### 2. 加载训练好的模型权重

```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('best.pt')  # 替换为你自己的模型路径
```

---

## ✅ 四、单张图片推理

```python
import cv2

def detect_military_vehicle(image_path):
    # 读取图像
    img = cv2.imread(image_path)

    # 使用模型进行预测
    results = model(img)

    # 遍历结果并绘制边界框
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = box.conf.item()
            cls_id = int(box.cls.item())
            label = model.names[cls_id]

            # 绘制边界框和标签
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f'{label} {conf:.2f}', (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # 显示结果
    cv2.imshow("Military Vehicle Detection", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# 示例调用
detect_military_vehicle("test_image.jpg")
```

---

## ✅ 五、实时视频流检测（摄像头/视频文件）

```python
def real_time_detection(source=0):  # source=0 表示默认摄像头；source="video.mp4" 表示视频文件
    cap = cv2.VideoCapture(source)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 使用模型推理
        results = model(frame)

        # 绘制检测结果
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = box.conf.item()
                cls_id = int(box.cls.item())
                label = model.names[cls_id]

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f'{label} {conf:.2f}', (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # 显示帧
        cv2.imshow("Real-time Military Vehicle Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# 调用实时检测
real_time_detection()  # 或者 real_time_detection("video.mp4")
```

---

## ✅ 六、Web API 接口部署（Flask）

如果你想将这个系统部署为 Web 接口服务，可以使用 Flask 构建一个简单的 RESTful API。

### 6.1 创建 Flask 服务

```python
from flask import Flask, request, jsonify
import numpy as np
from PIL import Image
import io
import cv2

app = Flask(__name__)

@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    img_bytes = file.read()
    img = Image.open(io.BytesIO(img_bytes))
    img = np.array(img)[:, :, ::-1]  # RGB -> BGR

    results = model(img)

    detections = []
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = box.conf.item()
            cls_id = int(box.cls.item())
            label = model.names[cls_id]
            detections.append({
                "class": label,
                "confidence": conf,
                "bbox": [x1, y1, x2, y2]
            })

    return jsonify(detections)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
```

### 6.2 启动服务后，可通过 Postman 测试上传图片：

- 请求方式：POST
- URL：`http://localhost:5000/detect`
- 表单字段：`image`（上传一张图片）

---

## ✅ 七、模型导出（ONNX / TensorRT / CoreML）对于不同的设备，同学做个参考而已

如果你希望在边缘设备或移动端部署，可以将模型导出为 ONNX 格式：

```bash
yolo export model=best.pt format=onnx
```

支持的格式包括：`onnx`, `engine(TensorRT)`, `coreml`, `tflite`, `pb(tensorflow)` 等。

---


