
# %%
import numpy as np

#FEATURE MATRIX X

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

X = np.array(X, dtype=float)

print("FEATURE MATRIX X:")
print(X)

print("\nSHAPE:")
print(X.shape)

#TRANSPOSING THE MATRIX

XT = X.T

print("\nTRANSPOSED MATRIX:")
print(XT)

print("\nTRANSPOSED SHAPE:")
print(XT.shape)

#CALCULATING GRAM MATRIX

XTX = X.T.dot(X)

print("\nGRAM MATRIX:")
print(XTX)

print("\nGRAM MATRIX SHAPE:")
print(XTX.shape)


#INVERSING THE MATRIX

XTX_inv = np.linalg.inv(XTX)

print("\nINVERSE GRAM MATRIX:")
print(XTX_inv)

#CHECKING THE INVERSE 

print("\nINVERSE VERIFICATION:")
print(XTX.dot(XTX_inv).round(2))

#INTRODUCING TARGET VALUES

y = np.array([
    100, 200, 150,
    250, 100, 200,
    150, 250, 120
], dtype=float)

print("\nTARGET VECTOR Y:")
print(y)

print("Shape:", y.shape)

# First multiply the transpose by the target vector
XTy = X.T.dot(y)

print("\nX TRANSPOSE TIMES Y:")
print(XTy)

# Then multiply by the inverse Gram matrix
w_full = XTX_inv.dot(XTy)

print("\nCALCULATED WEIGHTS:")
print(w_full)

#ADDING THE BIAS TERM 

ones = np.ones(X.shape[0])

X_with_bias = np.column_stack([ones, X])

print("\nFEATURE MATRIX WITH BIAS:")
print(X_with_bias)