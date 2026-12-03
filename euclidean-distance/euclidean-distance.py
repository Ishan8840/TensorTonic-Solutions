import numpy as np

def euclidean_distance(x: list, y: list) -> float:
    """
    Returns the Euclidean distance as a Python float.
    """
    x = np.array(x)
    y = np.array(y)

    sqr = (x - y) ** 2
    sum = np.sum(sqr, axis=0)

    return np.sqrt(sum)