"""K230 摆球赛项 - 车上采集补充数据脚本
把这个脚本改名为 main.py 放到 TF 卡根目录，K230 上电就自动开始录，
存到 /sdcard/pendulum_v2/。跑完把 TF 卡拔下来拷图到电脑。

**注意**：拍之前把 K230 摄像头**固定在最终比赛位置**，中途不要动。
"""
import os, time
from media.sensor import *
from media.display import *
from media.media import *

SAVE_DIR    = "/sdcard/pendulum_v2"
INTERVAL_MS = 300        # 每张间隔 300ms = ~3.3 张/秒
MAX_IMAGES  = 500        # 采集上限，够就够
QUALITY     = 90
FRAMESIZE   = Sensor.HD  # 1280x720，跟原来一致

try: os.mkdir(SAVE_DIR)
except: pass

# 自动找一个没用过的编号前缀
run = 0
while True:
    try:
        os.stat("%s/v2_%02d_00000.jpg" % (SAVE_DIR, run))
        run += 1
    except:
        break
print("this run =", run)

sensor = Sensor()
sensor.reset()
sensor.set_framesize(FRAMESIZE)
sensor.set_pixformat(Sensor.RGB565)
Display.init(Display.VIRT, sensor.width(), sensor.height(), to_ide=True)
MediaManager.init()
sensor.run()

i = 0
try:
    while i < MAX_IMAGES:
        img = sensor.snapshot()
        img.draw_string_advanced(10, 10, 30,
                                 "v2_%02d  #%d" % (run, i),
                                 color=(255, 0, 0))
        Display.show_image(img)
        path = "%s/v2_%02d_%05d.jpg" % (SAVE_DIR, run, i)
        img.save(path, quality=QUALITY)
        if i % 20 == 0:
            print("saved", path)
        i += 1
        time.sleep_ms(INTERVAL_MS)
except KeyboardInterrupt:
    print("stopped at", i)
finally:
    sensor.stop()
    Display.deinit()
    MediaManager.deinit()
    print("total saved:", i)
