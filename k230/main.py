import time

from machine import FPIOA, Pin


# 亚博 K230 标准版板载按键（GPIO61）。
# 这里直接使用 machine 模块，不再依赖 SD 卡里的 ybUtils/YbKey.py。
fpioa = FPIOA()
fpioa.set_function(61, FPIOA.GPIO0 + 61, ie=1, oe=0)
key = Pin(61, Pin.IN, pull=Pin.PULL_UP, drive=7)

abort_main = 0
if key.value() == 0:
    time.sleep_ms(10)
    if key.value() == 0:
        abort_main = 1

if not abort_main:
    time.sleep(3)
    exec(open("/sdcard/pendulum_ai/stream_detect.py").read())
