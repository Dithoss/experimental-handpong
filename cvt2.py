import cv2
import mediapipe as mp
import math
import numpy as np

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

def calculate_angle(a, b, c):
    """Menghitung sudut antara 3 titik (dalam derajat)"""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle

while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    image = cv2.flip(image, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # Ambil koordinat shoulder, elbow, wrist
        lm = results.pose_landmarks.landmark
        shoulder = [lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].x,
                    lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].y]
        elbow = [lm[mp_pose.PoseLandmark.RIGHT_ELBOW].x,
                 lm[mp_pose.PoseLandmark.RIGHT_ELBOW].y]
        wrist = [lm[mp_pose.PoseLandmark.RIGHT_WRIST].x,
                 lm[mp_pose.PoseLandmark.RIGHT_WRIST].y]

        # Hitung sudut
        angle = calculate_angle(shoulder, elbow, wrist)

        # Tentukan deteksi otot berdasarkan sudut siku
        if angle < 50:
            label = "Bicep Flex (Short/Long Head)"
        elif 80 < angle < 110:
            label = "Resting Arm"
        else:
            label = "Tricep / Front Delt"

        cv2.putText(image, f"Angle: {int(angle)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(image, f"{label}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Muscle Analyzer", image)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
