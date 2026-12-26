"""ML Zoomcamp 2.14: tune the regularization parameter on validation data.

Lesson:
https://github.com/Vlados392/machine-learning-zoomcamp/blob/main/02-regression/14-tuning-model.md
"""

from pathlib import Path

import numpy as np
import pandas as pd


# 1. Load and clean data.csv from the same folder as this script.
df = pd.read_csv("data.csv")
df.columns = df.columns.str.lower().str.replace(" ", "_")

strings = df.select_dtypes(include=["object", "string"]).columns
for col in strings:
    df[col] = df[col].str.lower().str.replace(" ", "_")


# 2. Use the lesson's 60% / 20% / 20% split and random seed.
n = len(df)
n_val = int(n * 0.2)
n_test = int(n * 0.2)
n_train = n - n_val - n_test

np.random.seed(2)
idx = np.arange(n)
np.random.shuffle(idx)

df_train = df.iloc[idx[:n_train]].reset_index(drop=True)
df_val = df.iloc[idx[n_train:n_train + n_val]].reset_index(drop=True)
df_test = df.iloc[idx[n_train + n_val:]].reset_index(drop=True)

y_train = np.log1p(df_train.msrp.values)
y_val = np.log1p(df_val.msrp.values)
y_test = np.log1p(df_test.msrp.values)

del df_train["msrp"]
del df_val["msrp"]
del df_test["msrp"]


# 3. Keep the features from the categorical variables lesson.
base = ["engine_hp", "engine_cylinders", "highway_mpg",
        "city_mpg", "popularity"]

categorical_variables = [
    "make", "engine_fuel_type", "transmission_type", "driven_wheels",
    "market_category", "vehicle_size", "vehicle_style",
]

# Choose categories using training data and reuse them for every dataset.
categories = {}
for c in categorical_variables:
    categories[c] = list(df_train[c].value_counts().head().index)
    print("\nSELECTED CATEGORIES FOR %s:" % c)
    print(categories[c])


def prepare_X(df):
    df = df.copy()
    features = base.copy()

    # 2017 is the reference year used in the course's car dataset.
    df["age"] = 2017 - df.year
    features.append("age")

    for v in [2, 3, 4]:
        df["num_doors_%s" % v] = (df.number_of_doors == v).astype("int")
        features.append("num_doors_%s" % v)

    for c, values in categories.items():
        for v in values:
            df["%s_%s" % (c, v)] = (df[c] == v).astype("int")
            features.append("%s_%s" % (c, v))

    df_num = df[features]
    df_num = df_num.fillna(0)
    X = df_num.values
    return X


# 4. Use the regularized normal equation from the previous lesson.
def train_linear_regression_reg(X, y, r=0.001):
    ones = np.ones(X.shape[0])
    X = np.column_stack([ones, X])

    XTX = X.T.dot(X)
    XTX = XTX + r * np.eye(XTX.shape[0])

    XTX_inv = np.linalg.inv(XTX)
    w_full = XTX_inv.dot(X.T).dot(y)
    return w_full[0], w_full[1:]


def rmse(y, y_pred):
    error = y - y_pred
    mse = (error ** 2).mean()
    return np.sqrt(mse)


# 5. Try exactly the regularization values from lesson 2.14.
# Each row shows r, the bias w0, and validation RMSE on log-prices.
print("\nTUNING REGULARIZATION:")
print("r, bias (w0), validation RMSE")

for r in [0.0, 0.00001, 0.0001, 0.001, 0.1, 1, 10]:
    X_train = prepare_X(df_train)
    w0, w = train_linear_regression_reg(X_train, y_train, r=r)

    X_val = prepare_X(df_val)
    y_pred = w0 + X_val.dot(w)
    score = rmse(y_val, y_pred)

    print(r, w0, score)


# 6. The lesson chooses r=0.001 because small positive values perform similarly.
r = 0.001
X_train = prepare_X(df_train)
w0, w = train_linear_regression_reg(X_train, y_train, r=r)

X_val = prepare_X(df_val)
y_pred = w0 + X_val.dot(w)
score = rmse(y_val, y_pred)

print("\nSELECTED REGULARIZATION:", r)
print("VALIDATION RMSE:", score)
print("\nTRAINING MATRIX SHAPE:", X_train.shape)
print("VALIDATION MATRIX SHAPE:", X_val.shape)

# The test split is reserved for the next lesson, after tuning is complete.



#TESTING DATAFRAME

df_full_train = pd.concat([df_train, df_val])
df_full_train = df_full_train.reset_index(drop=True)
X_full_train = prepare_X(df_full_train)
y_full_train = np.concatenate([y_train, y_val])
w0, w = train_linear_regression_reg(X_full_train, y_full_train, r=0.001)
print(r, df_full_train)

print("\nBIAS (w0):")
print(w0)

print("\nFEATURE WEIGHTS:")
print(w)

X_test = prepare_X(df_test)
y_pred = w0 + X_test.dot(w)
score = rmse(y_test, y_pred)
print("TEST RMSE:", score)

car = df_test.iloc[20].to_dict()
print("\nCAR 20 TO DICT:", car)

df_small = pd.DataFrame([car])
X_small = prepare_X(df_small)
print(X_small)

y_pred = w0 + X_small.dot(w)
y_pred = y_pred[0]
print(y_pred)

print(np.expm1(y_pred))
print(np.expm1(y_test[20]))

