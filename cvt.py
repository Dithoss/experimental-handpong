import cv2
import numpy as np
import mediapipe as mp
import random

cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

ball_pos = [320, 240]
ball_radius = 15
ball_vel = [5, 5]

paddle_width = 100
paddle_height = 20
paddle_y = 450
paddle_x = 320

score = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1) 
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            cx = int(handLms.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].x * w)
            paddle_x = cx
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

    ball_pos[0] += ball_vel[0]
    ball_pos[1] += ball_vel[1]

    if ball_pos[0] <= ball_radius or ball_pos[0] >= w - ball_radius:
        ball_vel[0] *= -1
    if ball_pos[1] <= ball_radius:
        ball_vel[1] *= -1

    if (paddle_y - ball_radius <= ball_pos[1] <= paddle_y) and \
       (paddle_x - paddle_width//2 <= ball_pos[0] <= paddle_x + paddle_width//2):
        ball_vel[1] *= -1
        score += 1


    if ball_pos[1] > h:
        ball_pos = [random.randint(100, 500), 100]
        score = 0
        ball_vel = [random.choice([-5, 5]), 5]


    cv2.rectangle(frame,
                  (paddle_x - paddle_width//2, paddle_y),
                  (paddle_x + paddle_width//2, paddle_y + paddle_height),
                  (0, 255, 0), -1)
    
    cv2.circle(frame, tuple(ball_pos), ball_radius, (0, 0, 255), -1)

    cv2.putText(frame, f"Score: {score}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Hand Pong Game", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
