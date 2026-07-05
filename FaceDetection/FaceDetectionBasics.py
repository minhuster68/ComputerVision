import cv2
import mediapipe as mp
import time

cap = cv2.VideoCapture(r'C:\minh\ComputerVision\FaceDetection\FaceVideos\FaceVideos_3.mp4')     #đọc video
pTime = 0
cv2.namedWindow("Image", cv2.WINDOW_NORMAL)

#khởi tạo facedetection
mpFaceDetection = mp.solutions.face_detection
mpDraw = mp.solutions.drawing_utils
faceDetection = mpFaceDetection.FaceDetection(0.5,1.0)    #minDetectionCon = 0.75 ; model_selection = 1

while True:
    success, img = cap.read()

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = faceDetection.process(imgRGB)
    print(results)

    if results.detections:
        for id, detection in enumerate(results.detections):
            # mpDraw.draw_detection(img, detection)
            # print(id, detection)
            # print(detection.score)
            # print(detection.location_data.relative_bounding_box)
            bboxC = detection.location_data.relative_bounding_box           #lấy bounding box, bboxC tọa độ tỉ lệ 0-1
            ih, iw, ic = img.shape        #lấy kích thước ảnh height width channels(số kênh màu)
            bbox = (
                int(bboxC.xmin * iw),       
                int(bboxC.ymin * ih),       #xmin,ymin: góc trên trái
                int(bboxC.width * iw),  
                int(bboxC.height * ih)      #width, height: kích thước
                )
            #cv2.rectangle(img, bbox, (255, 0, 255), 2)
            x, y, w, h = bbox
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 255), 2)
            cv2.putText(img, f'{int(detection.score[0] * 100)}%',       #score[0]: độ tin cậy (0->1)
                        (bbox[0], bbox[1] - 20), 
                        cv2.FONT_HERSHEY_PLAIN,
                        2, (255, 0, 255), 2
                        )       #hiển thị độ tin cậy

    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    cv2.putText(img, f'FPS: {int(fps)}', (20, 70), cv2.FONT_HERSHEY_PLAIN,
    3, (0, 255, 0), 2)
    cv2.imshow("Image", img)
    cv2.waitKey(1)#delay 1ms