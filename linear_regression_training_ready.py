
# %%
import numpy as np

np.set_printoptions(precision=6, suppress=True)

# 1. Toy feature matrix
X = np.array([
    [148, 24, 1385],
    [132, 25, 2031],
    [453, 11, 86],
    [158, 24, 185],
    [172, 25, 201],
    [413, 11, 86],
    [38, 54, 185],
    [142, 25, 431],
    [453, 31, 86],
], dtype=float)

print("STEP 1: Original X")
print(X)
print("Shape:", X.shape)

# 2. Transpose
XT = X.T

print("\nSTEP 2: Transpose")
print(XT)
print("Shape:", XT.shape)

# 3. Gram matrix
XTX = XT.dot(X)

print("\nSTEP 3: Gram matrix")
print(XTX)

# 4. Inverse
XTX_inv = np.linalg.inv(XTX)

print("\nSTEP 4: Inverse Gram matrix")
print(XTX_inv)

print("\nIdentity check:")
print(XTX.dot(XTX_inv).round(2))

# 5. Target values
y = np.array([
    100, 200, 150, 250, 100,
    200, 150, 250, 120
], dtype=float)

print("\nSTEP 5: Target vector")
print(y)

# 6. Weights without bias
XTy = XT.dot(y)
weights_no_bias = XTX_inv.dot(XTy)

print("\nSTEP 6: X transpose times y")
print(XTy)

print("\nWeights without bias:")
print(weights_no_bias)

# 7. Add the bias column
ones = np.ones(X.shape[0])
X_with_bias = np.column_stack([ones, X])

print("\nSTEP 7: Matrix with bias")
print(X_with_bias)

# 8. Normal equation with bias
XTX_bias = X_with_bias.T.dot(X_with_bias)
XTX_bias_inv = np.linalg.inv(XTX_bias)

w_full = XTX_bias_inv.dot(X_with_bias.T).dot(y)

w0 = w_full[0]
w = w_full[1:]

print("\nSTEP 8: Trained coefficients")
print("Bias:", w0)
print("Weights:", w)

# 9. Make predictions using learned weights
predictions = X_with_bias.dot(w_full)

print("\nSTEP 9: Predictions")
print(predictions)

print("\nActual vs predicted:")
for i in range(len(y)):
    print(
        f"Car {i+1}: "
        f"Actual = {y[i]:.2f}, "
        f"Predicted = {predictions[i]:.2f}"
    )

# 10. Define reusable training function
def train_linear_regression(X, y):
    ones = np.ones(X.shape[0])
    X_b = np.column_stack([ones, X])

    XTX = X_b.T.dot(X_b)
    XTX_inv = np.linalg.inv(XTX)

    w_full = XTX_inv.dot(X_b.T).dot(y)

    return w_full[0], w_full[1:]


print("\nSTEP 10: Function result")
bias, weights = train_linear_regression(X, y)

print("Bias:", bias)
print("Weights:", weights)
