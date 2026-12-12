"""Historical target windows."""


def recall_windows(observed_frames, stride, current):
    return [
        list(range(start, start + 4 * stride + 1, stride))
        for start in observed_frames
        if start + 4 * stride < current
    ]
