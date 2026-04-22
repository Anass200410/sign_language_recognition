# src/preprocessing/normalization.py

import numpy as np

def normalize_landmarks(landmarks):

    normalized = []

    for frame in landmarks:
        frame = np.array(frame).reshape(21, 3)

        wrist = frame[0]

        # translate
        frame = frame - wrist

        # scale
        ref = frame[9]
        scale = np.linalg.norm(ref)

        if scale > 0:
            frame = frame / scale

        normalized.append(frame.flatten())

    return np.array(normalized)