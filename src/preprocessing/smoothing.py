# src/preprocessing/smoothing.py

import numpy as np

def moving_average(data, window=3):
    if len(data) < window:
        return data

    smoothed = []

    for i in range(len(data)):
        start = max(0, i - window + 1)
        smoothed.append(np.mean(data[start:i+1], axis=0))

    return np.array(smoothed)