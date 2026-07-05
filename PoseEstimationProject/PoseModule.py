import cv2
import mediapipe as mp
import time
import math     #tính toán góc (atan2, degree)

cv2.namedWindow("Image", cv2.WINDOW_NORMAL)        #tạo cửa sổ hiển thị có thể resize

class poseDetector():           #class gom toàn bộ xử lý pose
    def __init__(self, mode=False, complexity=1, smooth=True,
                    detectionCon=0.5, trackCon=0.5):
        #mode: ảnh tĩnh hay video           complexity: độ chính xác model (0-2)
        #smooth: làm mượt landmark          dectectionCon: độ tin cậy detect            trackCon: độ tin cậy track
            # 1. Định nghĩa các thuộc tính trước
        self.mode = mode
        self.complexity = complexity        # Dòng này cực kỳ quan trọng, phải có self.
        self.smooth = smooth
        self.detectionCon = detectionCon
        self.trackCon = trackCon    
        self.mpDraw = mp.solutions.drawing_utils        #vẽ xương
        self.mpPose = mp.solutions.pose                 #module pose
            # 2. Sau đó mới truyền chúng vào hàm Pose()
        self.pose = self.mpPose.Pose(
            static_image_mode=self.mode,
            model_complexity=self.complexity,       # Bây giờ self.complexity đã tồn tại
            smooth_landmarks=self.smooth,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )           #đây là AI model detect xương người
    def findPose(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)           #chuyển màu từ BGR (openCV dùng) sang RGB (mediapipe dùng)
        self.results = self.pose.process(imgRGB)                #trả về pose_landmarks (33 điểm cơ thể)
        if self.results.pose_landmarks:
            if draw:
                self.mpDraw.draw_landmarks(img, self.results.pose_landmarks,
                                           self.mpPose.POSE_CONNECTIONS)            #vẽ các điểm + nối xương
        return img
    def findPosition(self, img, draw=True):
        self.lmList = []            #tạo list chứa các landmarks
        if self.results.pose_landmarks:
            for id, lm in enumerate(self.results.pose_landmarks.landmark):    #duyệt từng điểm. id(0-32). lm:tọa độ chuẩn hóa(0-1)
                h, w, c = img.shape
                # print(id, lm)
                cx, cy = int(lm.x * w), int(lm.y * h)       #chuyển về tọa độ thật
                self.lmList.append([id, cx, cy])            #lưu vào list
                if draw:
                    cv2.circle(img, (cx, cy), 5, (255, 0, 0), cv2.FILLED)       #vẽ điểm
        return self.lmList
    def findAngle(self, img, p1, p2, p3, draw=True):
        # lấy tọa độ
        x1, y1 = self.lmList[p1][1:]
        x2, y2 = self.lmList[p2][1:]
        x3, y3 = self.lmList[p3][1:]
        # tính góc theo công thức vecto
        angle = math.degrees(math.atan2(y3 - y2, x3 - x2) -
                             math.atan2(y1 - y2, x1 - x2))
        if angle < 0:
            angle += 360
        # print(angle)
        if draw:
            #vẽ đoạn thẳng
            cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 3)
            cv2.line(img, (x3, y3), (x2, y2), (255, 255, 255), 3)
            #vẽ điểm
            cv2.circle(img, (x1, y1), 10, (0, 0, 255), cv2.FILLED)
            cv2.circle(img, (x1, y1), 15, (0, 0, 255), 2)
            cv2.circle(img, (x2, y2), 10, (0, 0, 255), cv2.FILLED)
            cv2.circle(img, (x2, y2), 15, (0, 0, 255), 2)
            cv2.circle(img, (x3, y3), 10, (0, 0, 255), cv2.FILLED)
            cv2.circle(img, (x3, y3), 15, (0, 0, 255), 2)
            #hiển thị góc
            cv2.putText(img, str(int(angle)), (x2 - 50, y2 + 50),
                        cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
        return angle
def main():
    cap = cv2.VideoCapture(r'C:\minh\ComputerVision\PoseEstimationProject\PoseVideos\PoseVideos_1.mp4')
    pTime = 0
    detector = poseDetector()
    while True:
        success, img = cap.read()
        img = detector.findPose(img)
        lmList = detector.findPosition(img, draw=False)
        if len(lmList) != 0:
            print(lmList[14])
            cv2.circle(img, (lmList[14][1], lmList[14][2]), 15, (0, 0, 255), cv2.FILLED)
        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime
        cv2.putText(img, str(int(fps)), (70, 50), cv2.FONT_HERSHEY_PLAIN, 3,
                    (255, 0, 0), 3)
        cv2.imshow("Image", img)
        cv2.waitKey(1)
if __name__ == "__main__":
    main()