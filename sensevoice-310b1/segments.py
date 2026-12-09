"""Split at quiet intervals near the encoder limit, retaining all input samples."""

import numpy as np


def segments(audio, rate=16000):
    """Yield non-overlapping segments no longer than 15 seconds, preferring pauses."""
    maximum = 15 * rate
    start = 0
    while start < len(audio):
        end = min(start + maximum, len(audio))
        if end < len(audio):
            search_start = start + 10 * rate
            window = rate // 50
            region = audio[search_start:end]
            count = len(region) // window
            frames = region[: count * window].reshape(count, window)
            rms = np.sqrt(np.mean(frames * frames, axis=1))
            threshold = max(1e-4, float(np.percentile(rms, 80)) * 0.12)
            quiet = rms < threshold
            runs = []
            begin = None
            for i, value in enumerate(np.r_[quiet, False]):
                if value and begin is None:
                    begin = i
                elif not value and begin is not None:
                    if i - begin >= 8:
                        runs.append((begin, i))
                    begin = None
            if runs:
                left, right = runs[-1]
                end = search_start + ((left + right) // 2) * window
        yield start, end, audio[start:end]
        start = end
