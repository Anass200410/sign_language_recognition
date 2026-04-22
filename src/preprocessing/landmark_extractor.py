# src/preprocessing/landmark_extractor.py

import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5
)

def extract_landmarks(frames):
    all_landmarks = []

    for frame in frames:
        if frame is None:
            continue

        frame_rgb = frame[:, :, ::-1]
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]

            lm = []
            for point in hand.landmark:
                lm.extend([point.x, point.y, point.z])

            all_landmarks.append(lm)

        else:
            # SAFE fallback (NO EMPTY ARRAYS)
            all_landmarks.append([0] * 63)

    return np.array(all_landmarks)