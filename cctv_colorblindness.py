import cv2
import numpy as np

# RTSP URL 
RTSP_URL = 'rtsp://<USER>:<PASSWORD>@<IP>:<PORT>/<PATH>'
# เช่น: 'rtsp://user:pass@10.0.0.5:554/Streaming/Channels/101'

# ช่วง HSV สำหรับสีเขียว
lower_green = np.array([40, 40, 40])
upper_green = np.array([80, 255, 255])
# ช่วง HSV สำหรับสีแดง (2 ช่วง)
lower_red1  = np.array([0, 120, 70])
upper_red1  = np.array([10, 255, 255])
lower_red2  = np.array([170, 120, 70])
upper_red2  = np.array([180, 255, 255])

cap = cv2.VideoCapture(RTSP_URL)
if not cap.isOpened():
    raise RuntimeError("ไม่สามารถเปิดสตรีม RTSP ได้")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # แปลง BGR → HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # สร้าง Mask สีเขียว กับ สีแดง
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    mask_r1    = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_r2    = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red   = cv2.bitwise_or(mask_r1, mask_r2)

    # ลดความสว่างทั่วภาพก่อน (50%)
    hsv[..., 2] = hsv[..., 2] * 0.5

    # เพิ่มความสว่างให้โซนสีแดง (150%) และลดให้เขียวหนักขึ้น (30%)
    hsv[..., 2] = np.where(mask_red > 0,
                           np.minimum(hsv[..., 2] * 1.5, 255),
                           hsv[..., 2])
    hsv[..., 2] = np.where(mask_green > 0,
                           hsv[..., 2] * 0.3,
                           hsv[..., 2])

    # แปลง HSV → BGR
    filtered = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    cv2.imshow("Filtered Stream", filtered)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
