"""WiFi 独立启动测试 - 把结果写到 log.txt"""
import time, network

LOG = "/sdcard/pendulum_ai/log.txt"

def log(msg):
    print(msg)
    with open(LOG, "a") as f:
        f.write(msg + "\n")

log("=== wifi_test start ===")
log("waiting 15s for WiFi module...")
time.sleep(15)

log("creating WLAN STA...")
wlan = network.WLAN(network.STA_IF)
log("WLAN created, active=" + str(wlan.active()))

log("connecting to 'YOUR_WIFI_SSID'...")
wlan.connect("YOUR_WIFI_SSID", "YOUR_WIFI_PASSWORD")

for i in range(60):
    if wlan.isconnected():
        break
    time.sleep(1)
    log("try " + str(i))

if wlan.isconnected():
    ip = wlan.ifconfig()[0]
    log("SUCCESS! IP=" + ip)
else:
    log("FAILED after 60s")
    log("status=" + str(wlan.status()))

log("=== done ===")
