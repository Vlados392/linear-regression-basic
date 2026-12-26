import pandas as pd
import numpy as np

# =====================================
# 1. LOAD AND CLEAN THE DATASET
# =====================================

df = pd.read_csv("data.csv")
df.columns = df.columns.str.lower().str.replace(" ", "_")

strings = df.select_dtypes(include=["object", "string"]).columns

for col in strings:
    df[col] = df[col].str.lower().str.replace(" ", "_")

print(df)


# =====================================
# 2. RECREATE THE TRAINING DATASET
# =====================================

n = len(df)

n_val = int(n * 0.2)
n_test = int(n * 0.2)
n_train = n - n_val - n_test

np.random.seed(2)

idx = np.arange(n)
np.random.shuffle(idx)

df_train = df.iloc[idx[:n_train]].reset_index(drop=True)

# =====================================
# 3. MANUALLY SELECT THE THREE CARS
# =====================================

car_indices = [1, 2, 10]

cars = df_train.iloc[car_indices]

# =====================================
# 4. EXTRACT FEATURE VECTORS
# =====================================

features = ["engine_hp", "city_mpg", "popularity"]

x1 = cars.iloc[0][features].to_numpy(dtype=float)
x2 = cars.iloc[1][features].to_numpy(dtype=float)
x10 = cars.iloc[2][features].to_numpy(dtype=float)

print("\nORIGINAL FEATURE VECTORS:")
print("x1:", x1)
print("x2:", x2)
print("x10:", x10)

# =====================================
# 5. ADD THE BIAS FEATURE
# =====================================

x1 = np.insert(x1, 0, 1)
x2 = np.insert(x2, 0, 1)
x10 = np.insert(x10, 0, 1)

print("\nFEATURE VECTORS WITH BIAS:")
print("x1:", x1)
print("x2:", x2)
print("x10:", x10)


# =====================================
# 6. CREATE FEATURE MATRIX X
# =====================================

X = np.array([x1, x2, x10])

print("\nFEATURE MATRIX X:")
print(X)

print("\nMATRIX SHAPE:")
print(X.shape)

# =====================================
# 7. DEFINE REGRESSION WEIGHTS
# =====================================

w0 = 7.17
w = np.array([0.01, 0.04, 0.002])

w_new = np.concatenate(([w0], w))

print("\nWEIGHT VECTOR:")
print(w_new)

# =====================================
# 8. LINEAR REGRESSION FUNCTION
# =====================================

def linear_regression(X):
    return X.dot(w_new)

print(linear_regression(X))

# =====================================
# 9. PREDICT ALL THREE CAR PRICES
# =====================================

predictions = linear_regression(X)

print("\nPREDICTED LOG-PRICES:")
print(predictions)


# =====================================
# 10. CONVERT LOG-PRICES TO DOLLARS
# =====================================

prices = np.expm1(predictions)

print("\nPREDICTED PRICES IN DOLLARS:")

for i, price in enumerate(prices):
    print(f"Car at training row {car_indices[i]}: ${price:,.2f}")


