"""K230 摆球检测 + WiFi 图传 (单线程版, 无需多通道)
电脑和 K230 都连手机热点, 浏览器打开 http://<IP>:8080 看实时画面
"""
import os, gc, time, ujson, socket, network, image
import nncase_runtime as nn
import ulab.numpy as np
import aicube
from machine import UART, FPIOA
from media.sensor import *
from media.display import *
from media.media import *

# ===== WiFi 配置 =====
WIFI_SSID     = "YOUR_WIFI_SSID"
WIFI_PASSWORD = "YOUR_WIFI_PASSWORD"
STREAM_PORT   = 8080

# ===== 串口配置 (与主控通信) =====
# UART3: TX=IO32(GPIO Pin5), GND=Pin7
UART_ID       = 3
UART_BAUD     = 115200

# ===== 标定参数 (球位置像素→mm转换) =====
CENTER_CX       = 568
PX_PER_5CM_R    = 199   # 中心到右12.5cm对应498像素 (1066-568)
PX_PER_5CM_L    = 202   # 中心到左12.5cm对应506像素 (568-62)

# ===== 参考框边界 (模型坐标) =====
REF_X_LEFT      = 62
REF_X_RIGHT     = 1066
REF_X_MINUS5    = 360
REF_X_PLUS5     = 777
REF_Y_TOP       = 300
REF_Y_BOTTOM    = 510

# ===== 显示配置 =====
DISPLAY_WIDTH  = ALIGN_UP(1280, 16)
DISPLAY_HEIGHT = 720
OUT_RGB888P_WIDTH = ALIGN_UP(1080, 16)
OUT_RGB888P_HEIGH = 720

# ===== 模型配置 =====
root_path   = "/sdcard/pendulum_ai/"
config_path = root_path + "deploy_config.json"
color_four = [(255, 0, 0, 255), (255, 0, 255, 0)]

def read_deploy_config(path):
    with open(path, 'r') as f:
        return ujson.load(f)

def connect_wifi():
    time.sleep(15)
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    time.sleep(2)
    wlan.connect(WIFI_SSID, WIFI_PASSWORD)
    for i in range(60):
        if wlan.isconnected():
            break
        time.sleep(1)
        print("connecting...", i)
    if not wlan.isconnected():
        raise Exception("WiFi failed")
    ip = wlan.ifconfig()[0]
    print("WiFi OK! IP:", ip)
    print("浏览器打开 http://%s:%d" % (ip, STREAM_PORT))
    return ip

def cx_to_offset_01mm(cx):
    """像素cx转换为相对中心偏移量，单位0.1mm，带符号"""
    dx = cx - CENTER_CX
    if dx >= 0:
        return dx * 500 // PX_PER_5CM_R
    else:
        return dx * 500 // PX_PER_5CM_L

def send_ball_frame(uart, cx, cy, detected):
    """发送一帧数据给主控
    帧格式: 0xAA [x_high] [x_low] [y_high] [y_low] [status] [checksum] 0x55
    x = 偏移量(0.1mm, 带符号两补码), y = 原始cy像素
    """
    if detected:
        offset = cx_to_offset_01mm(cx)
    else:
        offset = 0
    x = offset & 0xFFFF
    y = int(cy) & 0xFFFF
    status = 0x01 if detected else 0x00
    x_h = (x >> 8) & 0xFF
    x_l = x & 0xFF
    y_h = (y >> 8) & 0xFF
    y_l = y & 0xFF
    checksum = x_h ^ x_l ^ y_h ^ y_l ^ status
    frame = bytes([0xAA, x_h, x_l, y_h, y_l, status, checksum, 0x55])
    uart.write(frame)

def main():
    print("=== start ===")
    connect_wifi()

    # 串口初始化: IO32 → UART3_TX, IO33 → UART3_RX
    fpioa = FPIOA()
    fpioa.set_function(32, FPIOA.UART3_TXD)
    fpioa.set_function(33, FPIOA.UART3_RXD)
    uart = UART(UART_ID, baudrate=UART_BAUD)
    print("UART%d ready at %d baud" % (UART_ID, UART_BAUD))

    # 模型配置
    deploy_conf = read_deploy_config(config_path)
    kmodel_name = deploy_conf["kmodel_path"]
    labels = deploy_conf["categories"]
    confidence_threshold = deploy_conf["confidence_threshold"]
    nms_threshold = deploy_conf["nms_threshold"]
    img_size = deploy_conf["img_size"]
    num_classes = deploy_conf["num_classes"]
    nms_option = deploy_conf["nms_option"]
    anchors = deploy_conf["anchors"][0] + deploy_conf["anchors"][1] + deploy_conf["anchors"][2]
    kmodel_frame_size = img_size
    frame_size = [OUT_RGB888P_WIDTH, OUT_RGB888P_HEIGH]
    strides = [8, 16, 32]
    width, height = kmodel_frame_size

    # padding
    ori_w, ori_h = OUT_RGB888P_WIDTH, OUT_RGB888P_HEIGH
    ratio = min(width / ori_w, height / ori_h)
    new_w, new_h = int(ratio * ori_w), int(ratio * ori_h)
    dw, dh = (width - new_w) / 2, (height - new_h) / 2
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw - 0.1))

    # KPU
    kpu = nn.kpu()
    ai2d = nn.ai2d()
    kpu.load_kmodel(root_path + kmodel_name)
    ai2d.set_dtype(nn.ai2d_format.NCHW_FMT, nn.ai2d_format.NCHW_FMT, np.uint8, np.uint8)
    ai2d.set_pad_param(True, [0,0,0,0,top,bottom,left,right], 0, [114,114,114])
    ai2d.set_resize_param(True, nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
    ai2d_builder = ai2d.build([1,3,OUT_RGB888P_HEIGH,OUT_RGB888P_WIDTH], [1,3,height,width])

    # 摄像头 (只用2个通道)
    sensor = Sensor()
    sensor.reset()
    sensor.set_hmirror(False)
    sensor.set_vflip(False)
    sensor.set_framesize(width=DISPLAY_WIDTH, height=DISPLAY_HEIGHT)
    sensor.set_pixformat(PIXEL_FORMAT_YUV_SEMIPLANAR_420)
    sensor.set_framesize(width=OUT_RGB888P_WIDTH, height=OUT_RGB888P_HEIGH, chn=CAM_CHN_ID_2)
    sensor.set_pixformat(PIXEL_FORMAT_RGB_888_PLANAR, chn=CAM_CHN_ID_2)
    # 通道1: 推流专用 (RGB565 能存 JPEG)
    sensor.set_framesize(width=640, height=480, chn=CAM_CHN_ID_1)
    sensor.set_pixformat(Sensor.RGB565, chn=CAM_CHN_ID_1)

    sensor_bind_info = sensor.bind_info(x=0, y=0, chn=CAM_CHN_ID_0)
    Display.bind_layer(**sensor_bind_info, layer=Display.LAYER_VIDEO1)
    Display.init(Display.VIRT, width=DISPLAY_WIDTH, height=DISPLAY_HEIGHT, to_ide=True)
    osd_img = image.Image(DISPLAY_WIDTH, DISPLAY_HEIGHT, image.ARGB8888)

    # HTTP 服务器 (非阻塞)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", STREAM_PORT))
    srv.listen(1)
    print("server ready on port", STREAM_PORT)

    client = None
    last_count = -1
    frame_cnt = 0

    try:
        MediaManager.init()
        sensor.run()
        data = np.ones((1,3,width,height), dtype=np.uint8)
        ai2d_output_tensor = nn.from_numpy(data)
        print("running... (detection + stream)")

        while True:
            rgb888p_img = sensor.snapshot(chn=CAM_CHN_ID_2)
            if rgb888p_img.format() != image.RGBP888:
                continue

            # === AI 推理 ===
            ai2d_input = rgb888p_img.to_numpy_ref()
            ai2d_input_tensor = nn.from_numpy(ai2d_input)
            ai2d_builder.run(ai2d_input_tensor, ai2d_output_tensor)
            kpu.set_input_tensor(0, ai2d_output_tensor)
            kpu.run()
            results = []
            for i in range(kpu.outputs_size()):
                out_data = kpu.get_output_tensor(i)
                result = out_data.to_numpy()
                result = result.reshape((result.shape[0]*result.shape[1]*result.shape[2]*result.shape[3]))
                del out_data
                results.append(result)

            det_boxes = aicube.anchorbasedet_post_process(
                results[0], results[1], results[2],
                kmodel_frame_size, frame_size, strides,
                num_classes, confidence_threshold, nms_threshold,
                anchors, nms_option)

            # === 画框 + 打印坐标 ===
            osd_img.clear()
            # 红色参考矩形 + 中位线
            ox1 = int(REF_X_LEFT * DISPLAY_WIDTH // OUT_RGB888P_WIDTH)
            ox2 = int(REF_X_RIGHT * DISPLAY_WIDTH // OUT_RGB888P_WIDTH)
            oy1 = int(REF_Y_TOP * DISPLAY_HEIGHT // OUT_RGB888P_HEIGH)
            oy2 = int(REF_Y_BOTTOM * DISPLAY_HEIGHT // OUT_RGB888P_HEIGH)
            osd_img.draw_rectangle(ox1, oy1, ox2-ox1, oy2-oy1, color=(255,0,0), thickness=2)
            omx = int(CENTER_CX * DISPLAY_WIDTH // OUT_RGB888P_WIDTH)
            osd_img.draw_line(omx, oy1, omx, oy2, color=(255,0,0), thickness=2)
            om5 = int(REF_X_MINUS5 * DISPLAY_WIDTH // OUT_RGB888P_WIDTH)
            osd_img.draw_line(om5, oy1, om5, oy2, color=(255,0,0), thickness=2)
            op5 = int(REF_X_PLUS5 * DISPLAY_WIDTH // OUT_RGB888P_WIDTH)
            osd_img.draw_line(op5, oy1, op5, oy2, color=(255,0,0), thickness=2)
            ball_info = []
            if det_boxes:
                for det_boxe in det_boxes:
                    x1, y1, x2, y2 = det_boxe[2], det_boxe[3], det_boxe[4], det_boxe[5]
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    if cx < REF_X_LEFT or cx > REF_X_RIGHT or cy < REF_Y_TOP or cy > REF_Y_BOTTOM:
                        continue
                    pos_pct = int(cx * 100 / OUT_RGB888P_WIDTH)
                    score_val = round(det_boxe[1], 2)
                    ball_info.append((cx, cy, pos_pct, score_val, x1, y1, x2, y2))
                    # 绿色框跟着球走
                    w = float(x2 - x1) * DISPLAY_WIDTH // OUT_RGB888P_WIDTH
                    h = float(y2 - y1) * DISPLAY_HEIGHT // OUT_RGB888P_HEIGH
                    ox = int(x1 * DISPLAY_WIDTH // OUT_RGB888P_WIDTH)
                    oy = int(y1 * DISPLAY_HEIGHT // OUT_RGB888P_HEIGH)
                    osd_img.draw_rectangle(ox, oy, int(w), int(h), color=(0,0,0), thickness=3)
                    osd_img.draw_string_advanced(ox, oy-40, 30, "%+.1fmm" % (cx_to_offset_01mm(cx)/10.0), color=(0,0,0))
                    print("ball: cx=%d cy=%d offset=%.1fmm conf=%.2f" % (cx, cy, cx_to_offset_01mm(cx)/10.0, score_val))
            Display.show_image(osd_img, 0, 0, Display.LAYER_OSD3)

            # === 串口发送球位置给主控 (每帧都发) ===
            if ball_info:
                cx, cy = ball_info[0][0], ball_info[0][1]
                send_ball_frame(uart, cx, cy, True)
            else:
                send_ball_frame(uart, 0, 0, False)

            # === 网络推流 (每5帧发一次, 非阻塞) ===
            frame_cnt += 1
            if frame_cnt % 5 == 0:
                if client is None:
                    try:
                        client, addr = srv.accept()
                        print("client:", addr)
                        client.send(b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=f\r\n\r\n")
                    except:
                        pass
                if client:
                    try:
                        simg = sensor.snapshot(chn=CAM_CHN_ID_1)
                        # 红色参考矩形 + 中位线
                        sl = int(REF_X_LEFT * 640 / OUT_RGB888P_WIDTH)
                        sr = int(REF_X_RIGHT * 640 / OUT_RGB888P_WIDTH)
                        st = int(REF_Y_TOP * 480 / OUT_RGB888P_HEIGH)
                        sb = int(REF_Y_BOTTOM * 480 / OUT_RGB888P_HEIGH)
                        simg.draw_rectangle(sl, st, sr-sl, sb-st, color=(255,0,0), thickness=2)
                        smx = int(CENTER_CX * 640 / OUT_RGB888P_WIDTH)
                        simg.draw_line(smx, st, smx, sb, color=(255,0,0), thickness=2)
                        sm5 = int(REF_X_MINUS5 * 640 / OUT_RGB888P_WIDTH)
                        simg.draw_line(sm5, st, sm5, sb, color=(255,0,0), thickness=2)
                        sp5 = int(REF_X_PLUS5 * 640 / OUT_RGB888P_WIDTH)
                        simg.draw_line(sp5, st, sp5, sb, color=(255,0,0), thickness=2)
                        # 绿色框跟着球走
                        if ball_info:
                            for cx, cy, pos_pct, score_val, x1, y1, x2, y2 in ball_info:
                                sx1 = int(x1 * 640 / OUT_RGB888P_WIDTH)
                                sy1 = int(y1 * 480 / OUT_RGB888P_HEIGH)
                                sx2 = int(x2 * 640 / OUT_RGB888P_WIDTH)
                                sy2 = int(y2 * 480 / OUT_RGB888P_HEIGH)
                                simg.draw_rectangle(sx1, sy1, sx2-sx1, sy2-sy1, color=(0,0,0), thickness=2)
                                simg.draw_string_advanced(sx1, sy1-20, 18, "%+.1fmm" % (cx_to_offset_01mm(cx)/10.0), color=(0,0,0))
                        simg.save("/sdcard/pendulum_ai/_t.jpg", quality=35)
                        with open("/sdcard/pendulum_ai/_t.jpg", "rb") as f:
                            jdata = f.read()
                        client.send(b"--f\r\nContent-Type: image/jpeg\r\n\r\n")
                        client.send(jdata)
                        client.send(b"\r\n")
                    except Exception as e:
                        print("send err:", e)
                        try: client.close()
                        except: pass
                        client = None

            del ai2d_input_tensor
            gc.collect()
            rgb888p_img = None

    except KeyboardInterrupt:
        print("stopped")
    except Exception as e:
        print("error:", e)
    finally:
        os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
        try: del ai2d_output_tensor
        except: pass
        if client:
            try: client.close()
            except: pass
        srv.close()
        sensor.stop()
        Display.deinit()
        MediaManager.deinit()
        gc.collect()
        time.sleep(1)
        nn.shrink_memory_pool()
    print("done")

if __name__ == "__main__":
    main()
