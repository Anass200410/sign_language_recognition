import os
import numpy as np
import pandas as pd

from .video_loader import load_video
from .landmark_extractor import extract_landmarks
from .normalization import normalize_landmarks
from .smoothing import moving_average
from .feature_engineering import build_features
from .sliding_window import create_windows

from src.config.config import *


VALID_EXTENSIONS = [".mp4", ".avi", ".mov"]


def process_video(video_path, label):

    frames = load_video(video_path)

    if len(frames) < 2:
        print("Skipping (too short):", video_path)
        return [], []

    landmarks = extract_landmarks(frames)

    if landmarks is None or len(landmarks) < 2:
        print("Skipping (no landmarks):", video_path)
        return [], []

    landmarks = normalize_landmarks(landmarks)
    landmarks = moving_average(landmarks, SMOOTHING_WINDOW)

    features = build_features(landmarks)

    windows = create_windows(features, WINDOW_SIZE, STEP_SIZE)

    X, y = [], []

    for w in windows:
        X.append(w.flatten())
        y.append(label)

    return X, y


def build_dataset():

    X_all, y_all = [], []

    for class_name in os.listdir(DATA_PATH):

        class_path = os.path.join(DATA_PATH, class_name)

        if not os.path.isdir(class_path):
            continue

        for video_file in os.listdir(class_path):

            if not any(video_file.endswith(ext) for ext in VALID_EXTENSIONS):
                continue  # FIX .DS_Store + garbage files

            video_path = os.path.join(class_path, video_file)

            print("Processing:", video_path)

            X, y = process_video(video_path, class_name)

            X_all.extend(X)
            y_all.extend(y)

    df = pd.DataFrame(X_all)
    df["label"] = y_all

    df.to_csv(OUTPUT_CSV, index=False)

    print("DONE → Dataset saved:", OUTPUT_CSV)