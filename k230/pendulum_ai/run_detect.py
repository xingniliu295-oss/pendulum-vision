"""K230 摆球检测 - 摄像头实时推理 (适配 CanMV IDE 显示，无需 HDMI/LCD)"""
import os
import ujson
import aicube
from media.sensor import *
from media.display import *
from media.media import *
from time import *
import nncase_runtime as nn
import ulab.numpy as np
import time
import image
import gc

# ===== 修改点 1: 用 IDE 虚拟显示，不用 HDMI/LCD =====
DISPLAY_WIDTH  = ALIGN_UP(1280, 16)
DISPLAY_HEIGHT = 720

OUT_RGB888P_WIDTH = ALIGN_UP(1080, 16)
OUT_RGB888P_HEIGH = 720

# ===== 修改点 2: 路径改成你的实际目录 =====
root_path   = "/sdcard/pendulum_ai/"
config_path = root_path + "deploy_config.json"

debug_mode = 1

color_four = [(255, 0, 0, 255), (255, 0, 255, 0), (255, 255, 0, 0)]  # 简化色盘

def read_deploy_config(config_path):
    with open(config_path, 'r') as f:
        config = ujson.load(f)
    return config

def detection():
    print("det_infer start")
    deploy_conf = read_deploy_config(config_path)
    kmodel_name          = deploy_conf["kmodel_path"]
    labels               = deploy_conf["categories"]
    confidence_threshold = deploy_conf["confidence_threshold"]
    nms_threshold        = deploy_conf["nms_threshold"]
    img_size             = deploy_conf["img_size"]
    num_classes          = deploy_conf["num_classes"]
    nms_option           = deploy_conf["nms_option"]
    model_type           = deploy_conf["model_type"]
    if model_type == "AnchorBaseDet":
        anchors = deploy_conf["anchors"][0] + deploy_conf["anchors"][1] + deploy_conf["anchors"][2]

    kmodel_frame_size = img_size
    frame_size = [OUT_RGB888P_WIDTH, OUT_RGB888P_HEIGH]
    strides = [8, 16, 32]

    # padding 计算
    ori_w, ori_h = OUT_RGB888P_WIDTH, OUT_RGB888P_HEIGH
    width, height = kmodel_frame_size
    ratio = min(width / ori_w, height / ori_h)
    new_w, new_h = int(ratio * ori_w), int(ratio * ori_h)
    dw, dh = (width - new_w) / 2, (height - new_h) / 2
    top    = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left   = int(round(dw - 0.1))
    right  = int(round(dw - 0.1))

    kpu = nn.kpu()
    ai2d = nn.ai2d()
    kpu.load_kmodel(root_path + kmodel_name)
    ai2d.set_dtype(nn.ai2d_format.NCHW_FMT, nn.ai2d_format.NCHW_FMT,
                   np.uint8, np.uint8)
    ai2d.set_pad_param(True, [0,0,0,0,top,bottom,left,right], 0, [114,114,114])
    ai2d.set_resize_param(True, nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
    ai2d_builder = ai2d.build([1,3,OUT_RGB888P_HEIGH,OUT_RGB888P_WIDTH], [1,3,height,width])

    sensor = Sensor()
    sensor.reset()
    sensor.set_hmirror(False)
    sensor.set_vflip(False)

    # 通道 0：显示用
    sensor.set_framesize(width=DISPLAY_WIDTH, height=DISPLAY_HEIGHT)
    sensor.set_pixformat(PIXEL_FORMAT_YUV_SEMIPLANAR_420)
    # 通道 2：AI 推理用
    sensor.set_framesize(width=OUT_RGB888P_WIDTH, height=OUT_RGB888P_HEIGH, chn=CAM_CHN_ID_2)
    sensor.set_pixformat(PIXEL_FORMAT_RGB_888_PLANAR, chn=CAM_CHN_ID_2)

    sensor_bind_info = sensor.bind_info(x=0, y=0, chn=CAM_CHN_ID_0)
    Display.bind_layer(**sensor_bind_info, layer=Display.LAYER_VIDEO1)

    # ===== 修改点 3: 用 VIRT 虚拟显示，画面通过 USB 送到 CanMV IDE =====
    Display.init(Display.VIRT, width=DISPLAY_WIDTH, height=DISPLAY_HEIGHT, to_ide=True)

    osd_img = image.Image(DISPLAY_WIDTH, DISPLAY_HEIGHT, image.ARGB8888)
    last_count = -1  # 只在数量变化时打印

    try:
        MediaManager.init()
        sensor.run()
        rgb888p_img = None
        ai2d_input_tensor = None
        data = np.ones((1,3,width,height), dtype=np.uint8)
        ai2d_output_tensor = nn.from_numpy(data)

        while True:
            rgb888p_img = sensor.snapshot(chn=CAM_CHN_ID_2)
            if rgb888p_img.format() == image.RGBP888:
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
                gc.collect()

                det_boxes = aicube.anchorbasedet_post_process(
                    results[0], results[1], results[2],
                    kmodel_frame_size, frame_size, strides,
                    num_classes, confidence_threshold, nms_threshold,
                    anchors, nms_option)

                osd_img.clear()
                cur_count = len(det_boxes) if det_boxes else 0
                if cur_count != last_count:
                    print("检测到", cur_count, "个球")
                    last_count = cur_count
                if det_boxes:
                    for det_boxe in det_boxes:
                        x1, y1, x2, y2 = det_boxe[2], det_boxe[3], det_boxe[4], det_boxe[5]
                        # 计算球中心坐标（像素）
                        cx = int((x1 + x2) / 2)
                        cy = int((y1 + y2) / 2)
                        # 计算球在画面中的水平位置百分比（0%=最左, 100%=最右）
                        pos_pct = int(cx * 100 / OUT_RGB888P_WIDTH)
                        score_val = round(det_boxe[1], 2)
                        print("ball cx=%d cy=%d pos=%d%% conf=%.2f" % (cx, cy, pos_pct, score_val))

                        w = float(x2 - x1) * DISPLAY_WIDTH // OUT_RGB888P_WIDTH
                        h = float(y2 - y1) * DISPLAY_HEIGHT // OUT_RGB888P_HEIGH
                        x = int(x1 * DISPLAY_WIDTH // OUT_RGB888P_WIDTH)
                        y = int(y1 * DISPLAY_HEIGHT // OUT_RGB888P_HEIGH)
                        color = color_four[det_boxe[0] % len(color_four)][1:]
                        osd_img.draw_rectangle(x, y, int(w), int(h), color=color, thickness=3)
                        label = labels[det_boxe[0]]
                        score = str(round(det_boxe[1], 2))
                        # 在画面上也显示位置百分比
                        info = "%s %.2f pos:%d%%" % (label, score_val, pos_pct)
                        osd_img.draw_string_advanced(x, y - 40, 30, info, color=color)
                Display.show_image(osd_img, 0, 0, Display.LAYER_OSD3)
                gc.collect()
            rgb888p_img = None

    except KeyboardInterrupt:
        print("stopped by user")
    except Exception as e:
        print("error:", e)
    finally:
        os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
        try: del ai2d_input_tensor
        except: pass
        try: del ai2d_output_tensor
        except: pass
        sensor.stop()
        Display.deinit()
        MediaManager.deinit()
        gc.collect()
        time.sleep(1)
        nn.shrink_memory_pool()
    print("det_infer end")

if __name__ == "__main__":
    detection()
