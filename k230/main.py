import time
from ybUtils.YbKey import YbKey
key = YbKey()
abort_main = 0
if key.is_pressed():
    time.sleep_ms(10)
    if key.is_pressed():
        abort_main = 1

if not abort_main:
    time.sleep(3)
    exec(open("/sdcard/pendulum_ai/stream_detect.py").read())
