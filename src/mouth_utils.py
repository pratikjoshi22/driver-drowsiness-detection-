import numpy as np

def mouth_aspect_ratio(mouth):
    """
    mouth: list of (x, y) points
    """
    mouth = np.array(mouth)

    vertical = np.linalg.norm(mouth[0] - mouth[1])   # top to bottom lip
    horizontal = np.linalg.norm(mouth[2] - mouth[3]) # left to right corner

    mar = vertical / horizontal
    return mar
