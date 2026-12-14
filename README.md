# 2026 TI杯上海市大学生电子设计竞赛 —— 摆球视觉检测（K230）

本人负责本项目的**视觉识别部分**：数据集采集与标注、模型训练、K230 端模型部署、摆球位置标定、串口协议输出与无线图传。

- 竞赛：2026 年 TI 杯上海市大学生电子设计竞赛
- 奖项：二等奖
- 证书：[匿名版证书](docs/certificate_anonymized.jpg)（参赛学生姓名与参赛单位已隐去）
- 说明：本仓库只包含本人负责的视觉代码、模型和数据，不含主控、电机、机械等队友部分。

![检测效果示例](docs/demo_detection.jpg)

图中绿色框为目标球，画面上的 `-1.5mm` 为相对中心位置的偏移量。

## 1. 技术方案

### 1.1 数据集

- 最终版本：148 张 1280×720 图像
- 类别：`ball`（单类目标检测）
- 标注格式：YOLO 格式（`class cx cy w h`，归一化）
- 采集脚本：`k230/pendulum_ai/record_v2.py`（每 300 ms 保存一张，K230 摄像头固定位置连续采集）
- 数据文件：`dataset/images/`、`dataset/labels/`、`dataset/labels.txt`

### 1.2 模型

最终部署模型为 **AnchorBaseDet**（AICube / CanMV K230）：

| 项目 | 内容 |
| --- | --- |
| 任务类型 | 目标检测 |
| 模型 | AnchorBaseDet |
| Backbone | can2，small |
| 版本 / 宽度 | n / width_mult 0.5 |
| 输入尺寸 | 640×640 |
| 类别数 | 1（ball） |
| 训练轮数 | 50 epochs |
| Batch size | 16 |
| 优化器 | Adam，lr = 0.001 |
| 数据划分 | 80% / 10% / 10%（120 / 14 / 14 张） |
| 最终 kmodel | `best_AnchorBaseDet_can2_5_n_20260731011647.kmodel` |

训练配置见 [training/aicube_config.json](training/aicube_config.json)，数据划分文件见 `training/splits/`。

早期还做过 YOLOv8n 对比实验（2026-07-30，配置 100 epochs、batch 16、imgsz 640，`results.csv` 记录到 epoch 90），其训练记录保存在 `training/yolov8n/`（`args.yaml`、`results.csv`）。**最终 K230 部署采用的是上表的 AnchorBaseDet 模型，不是 YOLOv8n。**

### 1.3 K230 端实现

主程序为 `k230/pendulum_ai/stream_detect.py`，在 CanMV K230 上完成：

1. 初始化摄像头、AI2D 预处理与 KPU 推理（kmodel 输入 640×640）
2. 调用 `aicube.anchorbasedet_post_process` 得到检测框
3. 取检测框中心 `cx/cy`，按标定参数换算为相对中心位置的**带符号偏移量（单位 0.1 mm）**
4. 在 OSD 上绘制参考框、中心线和目标框，实时显示偏移量
5. 通过 UART3 把球位置发送给主控
6. 通过 WiFi 提供 MJPEG 实时图传（浏览器访问 `http://<K230_IP>:8080`）

#### 串口协议

- 串口：UART3，TX=IO32，RX=IO33，115200 bps
- 帧格式（8 字节）：

```text
0xAA | xH | xL | yH | yL | status | checksum | 0x55
```

| 字段 | 说明 |
| --- | --- |
| `x` | 水平偏移量，单位 0.1 mm，有符号 16 位补码；未检测到时为 0 |
| `y` | 检测框中心的原始像素 `cy` |
| `status` | 0x01 检测到球，0x00 未检测到 |
| `checksum` | `xH ^ xL ^ yH ^ yL ^ status` |

#### 标定参数

相机需固定在最终位置后标定，修改 `stream_detect.py` 中：

```python
CENTER_CX       = 568
PX_PER_5CM_R    = 199
PX_PER_5CM_L    = 202
REF_X_LEFT      = 62
REF_X_RIGHT     = 1066
REF_X_MINUS5    = 360
REF_X_PLUS5     = 777
REF_Y_TOP       = 300
REF_Y_BOTTOM    = 510
```

摄影头位置变化后需要重新标定这些参数。

## 2. 目录结构

```text
pendulum_vision/
├─ README.md
├─ .gitignore
├─ docs/
│  ├─ certificate_anonymized.jpg   # 匿名版获奖证书
│  └─ demo_detection.jpg           # 实际检测画面
├─ k230/                           # SD 卡端代码（复制到 /sdcard/ 下）
│  ├─ main.py                      # 入口：延时后执行 pendulum_ai/stream_detect.py
│  └─ pendulum_ai/
│     ├─ stream_detect.py          # 最终版：检测 + 串口发送 + WiFi 图传
│     ├─ run_detect.py             # CanMV IDE 调试用（虚拟显示）
│     ├─ record_v2.py              # 数据集采集脚本
│     ├─ wifi_test.py              # WiFi 连接测试脚本
│     ├─ deploy_config.json        # 部署配置（阈值、anchors、类别等）
│     └─ best_AnchorBaseDet_can2_5_n_20260731011647.kmodel
├─ dataset/
│  ├─ images/                      # 148 张 jpg
│  ├─ labels/                      # 148 个 YOLO txt
│  └─ labels.txt                   # 类别名：ball
└─ training/
   ├─ aicube_config.json           # AICube 训练配置
   ├─ splits/                      # train/val/test 划分文件
   └─ yolov8n/                     # 早期 YOLOv8n 训练记录
```

## 3. 运行与复现

### 3.1 硬件与固件

- 视觉模块：亚博智能 K230 标准版
- 原厂 SD 卡镜像：`SDCard K230 NO.60, Version 1.4.3`（2026-01-20）
- 编程环境：CanMV IDE（MicroPython / K230）

仓库只包含本人修改或新增的视觉文件。`main.py` 中按键检测依赖亚博原厂 SD 卡自带的 `ybUtils/YbKey.py`，因此**需要先使用原厂 SD 卡镜像**，不要直接把仓库当作完整系统镜像刷入。

### 3.2 部署到 K230

1. 把 `k230/main.py` 和 `k230/pendulum_ai/` 复制到 SD 卡根目录（即 `/sdcard/`）。
2. 修改 `stream_detect.py` 中的 WiFi 配置（仓库里是占位符）：

   ```python
   WIFI_SSID     = "YOUR_WIFI_SSID"
   WIFI_PASSWORD = "YOUR_WIFI_PASSWORD"
   ```

3. 将 K230 与电脑连接到同一局域网，上电后约 15 秒连接 WiFi，串口日志会打印 `http://<IP>:8080`。
4. 浏览器打开该地址即可看到实时图传；主控通过 UART3 接收 8 字节球位置帧。
5. 默认上电 3 秒后自动进入 `stream_detect.py`；按住按键可以跳过自定义程序。

### 3.3 调试与数据采集

- 在 CanMV IDE 中直接运行 `pendulum_ai/run_detect.py`，可通过 USB 虚拟显示看实时检测结果。
- 采集新数据时，把 `record_v2.py` 放到 SD 卡根目录并命名为 `main.py`（或修改入口），固定摄像头后运行，图片保存到 `/sdcard/pendulum_v2/`。

## 4. 说明与限制

- 训练在 AICube（K230 在线训练平台）完成，仓库中未包含训练脚本/notebook；训练配置、数据集、数据划分、最终模型与早期 YOLO 训练记录均已保留。
- 球的位置只做单目视觉的水平偏移估计，依赖摄像头固定位置和标定参数；摄像头被移动后需要重新标定。
- 模型只检测 `ball` 单类；未检测到目标时串口发送 `status=0`。
- `deploy_config.json` 中的置信度阈值设置为 0.4。
- `stream_detect.py` 和 `wifi_test.py` 已在仓库中移除真实 WiFi 账号和密码，使用前请自行填写。
- 旧版本模型、重复数据集、亚博原厂 SDK/示例、AICube 自动生成的部署示例 `det_image.py`/`det_video.py`、编译产物和日志未放入本仓库。
