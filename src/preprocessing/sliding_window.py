def create_windows(data, window_size, step):
    windows = []

    for i in range(0, len(data) - window_size + 1, step):
        windows.append(data[i:i+window_size])

    return windows