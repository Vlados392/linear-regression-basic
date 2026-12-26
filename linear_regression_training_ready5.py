
# %%
import numpy as np

X = [
    [148, 24, 1385],
    [132, 25, 2031],
    [453, 11, 86],
    [158, 24, 185],
    [172, 25, 201],
    [413, 11, 86],
    [38, 54, 185],
    [142, 25, 431],
    [453, 31, 86],
]

X = np.array(X)

XTX = X.T.dot(X)

XTX_inv = np.linalg.inv(XTX)

print(XTX.dot(XTX_inv).round(1))

y = [100, 200, 150, 250, 100, 200, 150, 250, 120]

w_full = XTX_inv.dot(X.T).dot(y)

ones = np.ones(X.shape[0])
X = np.column_stack([ones, X])

XTX = X.T.dot(X)
XTX_inv = np.linalg.inv(XTX)
w_full = XTX_inv.dot(X.T).dot(y)

w0 = w_full[0]
w = w_full[1:]


def train_linear_regression(X, y):
    ones = np.ones(X.shape[0])
    X = np.column_stack([ones, X])

    XTX = X.T.dot(X)
    XTX_inv = np.linalg.inv(XTX)
    w_full = XTX_inv.dot(X.T).dot(y)

    return w_full[0], w_full[1:]

w0, w = train_linear_regression(X[:, 1:], y)

print("Bias (w0):", w0)
print("Weights (w):", w)