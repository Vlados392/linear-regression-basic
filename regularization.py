import numpy as np

XTX = [
    [1, 2, 2],
    [2, 1, 1],
    [2, 1, 1],
]

XTX_inv = np.linalg.inv(XTX)
print(XTX_inv)

XTX = XTX + 0.01 * np.eye(3)
print(XTX)