
# %%
import pandas as pd
import numpy as np

# =====================================
# 1. LOAD AND CLEAN THE DATASET
# =====================================

df = pd.read_csv("data.csv")

df.columns = df.columns.str.lower().str.replace(" ", "_")

strings = df.select_dtypes(
    include=["object", "string"]
).columns

for col in strings:
    df[col] = df[col].str.lower().str.replace(" ", "_")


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

# IMPORTANT:
# Row 10 refers to the shuffled training dataset,
# not row 10 of the original CSV.


# =====================================
# 3. FIND THE ROLLS-ROYCE
# =====================================

rolls_royce = df_train[
    (df_train["make"] == "rolls-royce") &
    (df_train["model"] == "phantom_drophead_coupe") &
    (df_train["year"] == 2015)
]

print("\nMATCHING ROLLS-ROYCE CARS:")
print(rolls_royce.to_string())

# Verify the specific row used in the lesson
car = df_train.iloc[10]

print("\nCAR AT TRAINING ROW 10:")
print(car.to_string())

assert car["make"] == "rolls-royce"
assert car["model"] == "phantom_drophead_coupe"
assert car["year"] == 2015


# =====================================
# 4. EXTRACT THE THREE FEATURES
# =====================================

xi = car[[
    "engine_hp",
    "city_mpg",
    "popularity"
]].to_numpy(dtype=float)

print("\nFEATURE VECTOR:")
print(xi)


# =====================================
# 5. SET REGRESSION WEIGHTS
# =====================================

w0 = 7.17
w = np.array([0.01, 0.04, 0.002])


# =====================================
# 6. IMPLEMENT LINEAR REGRESSION
# =====================================

def linear_regression(xi):
    n = len(xi)

    pred = w0

    for j in range(n):
        pred = pred + w[j] * xi[j]

    return pred


# =====================================
# 7. CALCULATE THE PREDICTION
# =====================================

predicted_log_price = linear_regression(xi)

predicted_price = np.expm1(predicted_log_price)

print("\nPREDICTED LOG PRICE:")
print(predicted_log_price)

print("\nPREDICTED PRICE IN DOLLARS:")
print(f"${predicted_price:,.2f}")


# =====================================
# 8. COMPARE WITH THE ACTUAL PRICE
# =====================================

actual_price = car["msrp"]

print("\nACTUAL MSRP:")
print(f"${actual_price:,.2f}")

print("\nPREDICTION ERROR:")
print(f"${predicted_price - actual_price:,.2f}")


# =====================================
# 9. VERIFY USING NUMPY DOT PRODUCT
# =====================================

predicted_with_dot = w0 + xi.dot(w)

print("\nPREDICTION USING DOT PRODUCT:")
print(predicted_with_dot)


def dot(xi, w):
    n = len(xi)

    res = 0.0

    for j in range(n):
        res = res + xi[j] * w[j]

    return res

def linear_regression(xi):
    return w0 + dot(xi, w)

print(linear_regression(xi))

print("\nPRINT OUT THE THREE CARS:")

car_indices = [1, 2, 10]

cars = df_train.iloc[car_indices]

features = ["engine_hp", "city_mpg", "popularity"]

x1 = cars.iloc[0][features].to_numpy(dtype=float)
x2 = cars.iloc[1][features].to_numpy(dtype=float)
x10 = cars.iloc[2][features].to_numpy(dtype=float)

print("\nORIGINAL FEATURE VECTORS:")
print("x1:", x1)
print("x2:", x2)
print("x10:", x10)

prices = np.expm1(linear_regression(xi))

print("\nPREDICTED PRICES IN DOLLARS:")

for i, price in enumerate(prices):
    print(f"Car at training row {car_indices[i]}: ${price:,.2f}")

print("\nSTEP-BY-STEP MULTIPLICATION:")

for i in range(len(X)):
    print(f"\nCar at training row {car_indices[i]}:")

    total = 0.0

    for j in range(len(w_new)):
        product = X[i, j] * w_new[j]
        total += product

        print(
            f"X[{i}, {j}] * w[{j}] = "
            f"{X[i, j]} * {w_new[j]} = {product:.3f}"
        )

    print(f"Predicted log-price = {total:.3f}")
