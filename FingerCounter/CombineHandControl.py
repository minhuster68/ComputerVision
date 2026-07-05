import cv2
import time
import numpy as np
import math
import HandTrackingModule as htm

# Cấu hình Camera
wCam, hCam = 1280, 720 # Mở rộng khung hình để dễ nhìn 2 tay hơn
cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)

# Khởi tạo detector, mặc định maxHands=2
detector = htm.handDetector(detectionCon=0.75, maxHands=2)
tipIds = [4, 8, 12, 16, 20]
pTime = 0

while True:
    success, img = cap.read()
    img = detector.findHands(img)
    
    # Kiểm tra xem có bàn tay nào trên màn hình không
    if detector.results.multi_hand_landmarks:
        num_hands = len(detector.results.multi_hand_landmarks)
        
        # --- BÀN TAY 1 (handNo=0): ĐẾM SỐ NGÓN TAY ---
        if num_hands >= 1:
            lmList1 = detector.findPosition(img, handNo=0, draw=False)
            if len(lmList1) != 0:
                fingers = []
                
                # Logic ngón cái (đã fix)
                if lmList1[5][1] > lmList1[17][1]: 
                    if lmList1[tipIds[0]][1] > lmList1[tipIds[0] - 1][1]:
                        fingers.append(1)
                    else:
                        fingers.append(0)
                else: 
                    if lmList1[tipIds[0]][1] < lmList1[tipIds[0] - 1][1]:
                        fingers.append(1)
                    else:
                        fingers.append(0)
                
                # 4 ngón còn lại
                for id in range(1, 5):
                    if lmList1[tipIds[id]][2] < lmList1[tipIds[id] - 2][2]:
                        fingers.append(1)
                    else:
                        fingers.append(0)
                        
                totalFingers = fingers.count(1)
                
                # Hiển thị số lượng ngón tay
                cv2.rectangle(img, (20, 20), (200, 100), (0, 255, 0), cv2.FILLED) 
                cv2.putText(img, f'Count: {totalFingers}', (30, 75), 
                            cv2.FONT_HERSHEY_PLAIN, 3, (255, 255, 255), 3)

        # --- BÀN TAY 2 (handNo=1): ĐO KHOẢNG CÁCH ---
        if num_hands == 2:
            lmList2 = detector.findPosition(img, handNo=1, draw=False)
            if len(lmList2) != 0:
                # Lấy tọa độ ngón cái (4) và ngón trỏ (8)
                x1, y1 = lmList2[4][1], lmList2[4][2]
                x2, y2 = lmList2[8][1], lmList2[8][2]
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                
                # Vẽ UI đo khoảng cách
                cv2.circle(img, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
                cv2.circle(img, (x2, y2), 10, (255, 0, 255), cv2.FILLED)
                cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
                cv2.circle(img, (cx, cy), 10, (255, 0, 255), cv2.FILLED)
                
                # Tính độ dài bằng định lý Pytago
                length = math.hypot(x2 - x1, y2 - y1)
                
                # Quy đổi độ dài pixel (ước lượng 50 -> 300) sang phần trăm (0 -> 100)
                distancePer = np.interp(length, [50, 300], [0, 100])
                
                # Đổi màu tâm điểm nếu khoảng cách quá gần
                if length < 50:
                    cv2.circle(img, (cx, cy), 10, (0, 255, 0), cv2.FILLED)
                
                # Hiển thị % khoảng cách
                cv2.rectangle(img, (490, 20), (790, 100), (255, 0, 0), cv2.FILLED)
                cv2.putText(img, f'Dist: {int(distancePer)}%', (505, 75), 
                            cv2.FONT_HERSHEY_PLAIN, 3, (255, 255, 255), 3)

    # Tính toán và in FPS
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    cv2.putText(img, f'FPS: {int(fps)}', (1050, 70), cv2.FONT_HERSHEY_PLAIN,
                3, (0, 0, 255), 3)

    cv2.imshow("Multi-Task Hands", img)
    
    # Bấm 'q' để thoát
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
        
cap.release()
cv2.destroyAllWindows()