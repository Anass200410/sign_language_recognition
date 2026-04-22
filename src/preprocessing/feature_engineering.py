# src/preprocessing/feature_engineering.py

import numpy as np


# -----------------------------
# VELOCITY FEATURES
# -----------------------------
def compute_velocity(landmarks):

    if landmarks is None or len(landmarks) < 2:
        return np.zeros_like(landmarks)

    velocity = np.diff(landmarks, axis=0)

    # pad first frame (important for alignment)
    velocity = np.vstack([
        np.zeros_like(velocity[0]),
        velocity
    ])

    return velocity


# -----------------------------
# ANGLE FUNCTION (SAFE)
# -----------------------------
def angle(a, b, c):

    ba = a - b
    bc = c - b

    denom = (np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-6

    cos = np.dot(ba, bc) / denom

    return np.arccos(np.clip(cos, -1.0, 1.0))


# -----------------------------
# ANGLE FEATURES
# -----------------------------
def compute_angles(landmarks):

    angles_all = []

    for frame in landmarks:

        frame = frame.reshape(21, 3)

        joints = [
            (0,5,6), (5,6,7), (6,7,8),
            (0,9,10), (9,10,11), (10,11,12)
        ]

        angles = []

        for a, b, c in joints:
            angles.append(angle(frame[a], frame[b], frame[c]))

        angles_all.append(angles)

    return np.array(angles_all)


# -----------------------------
# FEATURE BUILDER
# -----------------------------
def build_features(landmarks, use_velocity=True, use_angles=True):

    features = [landmarks]

    if use_velocity:
        velocity = compute_velocity(landmarks)
        features.append(velocity)

    if use_angles:
        angles = compute_angles(landmarks)
        features.append(angles)

    return np.concatenate(features, axis=1)