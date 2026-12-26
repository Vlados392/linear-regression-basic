import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#Load and clean data
df = pd.read_csv('data.csv')
df.columns = df.columns.str.lower().str.replace(' ', '_')
strings = df.select_dtypes(include=['object', 'string', 'str']).columns
for col in strings:
    df[col] = df[col].str.lower().str.replace(' ', '_')

#Split the data
n = len(df)

n_val = int(n * 0.2)
n_test = int(n * 0.2)
n_train = n - n_val - n_test

np.random.seed(2)
idx = np.arange(n)
np.random.shuffle(idx)

df_train = df.iloc[idx[:n_train]].reset_index(drop=True)
df_val = df.iloc[idx[n_train:n_train+n_val]].reset_index(drop=True)
df_test = df.iloc[idx[n_train+n_val:]].reset_index(drop=True)

#Target variable, log-transformed prices
y_train = np.log1p(df_train.msrp.values)
y_val = np.log1p(df_val.msrp.values)
y_test = np.log1p(df_test.msrp.values)

#Removing target from feature DF
del df_train['msrp']
del df_val['msrp']
del df_test['msrp']

#Training function 
def train_linear_regression(X, y):
    ones = np.ones(X.shape[0])
    X = np.column_stack([ones, X])
    XTX = X.T.dot(X)
    XTX_inv = np.linalg.inv(XTX)
    w_full = XTX_inv.dot(X.T).dot(y)
    return w_full[0], w_full[1:]

#Select base features

base = ['engine_hp', 'engine_cylinders', 'highway_mpg',
        'city_mpg', 'popularity']
print("\nSELECTED FEATURES:")
print(base)

#Check if there are any missing values in the selected features
print("\nMISSING VALUES IN SELECTED FEATURES:")
print(df_train[base].isnull().sum())

#Prepare training matrix

X_train = df_train[base].fillna(0).values
print("\nTRAINING MATRIX SHAPE:")
print(X_train.shape)

#Training the baseline model

w0, w = train_linear_regression(X_train, y_train)
print("\nTRAINED BIAS:")
print(w0)
print("\nTRAINED WEIGHTS:")
print(w)

y_predictions = w0 + X_train.dot(w)

print("\n FIRST 10 PREDICTIONS OF LOG-PRICES:")
print(y_predictions[:10])

print("\n FIRST 10 ACTUAL LOG-PRICES:")
print(y_train[:10])

#COMPARE DISTRIBUTIONS

sns.histplot(y_predictions, bins=50, color='red', label='Predicted', alpha=0.5)
sns.histplot(y_train, color="blue", alpha=0.5, bins=50, label='Actual')
             
plt.xlabel("Log(Price + 1)")
plt.ylabel("Number of Cars")
plt.show()

#Calculating RMSE

def rmse(y, y_pred):
    error = y - y_pred
    mse = (error ** 2).mean()
    return np.sqrt(mse)

print(rmse(y_train, y_predictions))

#Computing RMSE on validation data

def prepare_X(df):
    df_num = df[base]
    df_num = df_num.fillna(0)
    X = df_num.values
    return X

X_train = prepare_X(df_train)
w0, w = train_linear_regression(X_train, y_train)

X_val = prepare_X(df_val)
y_pred = w0 + X_val.dot(w)

print("\nRMSE ON VALIDATION DATA:")
print(rmse(y_val, y_pred))

#ADDING A FEATURE 

def prepare_X(df):

    df = df.copy()

    df['age'] = 2017 - df.year
    features = base + ['age']

    df_num = df[features]
    df_num = df_num.fillna(0)
    X = df_num.values
    return X
print("Feature names:")
print(base + ['age'])

X_train = prepare_X(df_train)
w0, w = train_linear_regression(X_train, y_train)

X_val = prepare_X(df_val)
y_pred = w0 + X_val.dot(w)
rmse(y_val, y_pred)

print("\nRMSE WITH AGE FEATURE:")
print(rmse(y_val, y_pred))

print("\nMatrix shape:")
print(X_train.shape)

def prepare_X(df):
    df = df.copy()
    features = base.copy()

    df['age'] = 2017 - df.year
    features.append('age')

    for v in [2, 3, 4]:
        df['num_doors_%s' % v] = (df.number_of_doors == v).astype('int')
        features.append('num_doors_%s' % v)

    df_num = df[features]
    df_num = df_num.fillna(0)
    X = df_num.values
    return X

X_train = prepare_X(df_train)
w0, w = train_linear_regression(X_train, y_train)

X_val = prepare_X(df_val)
y_pred = w0 + X_val.dot(w)
rmse(y_val, y_pred)

print("\nRMSE WITH NUMBER OF DOORS:")
print(rmse(y_val, y_pred))

print("\nMatrix shape:")
print(X_train.shape)

#ADDING MAKE
print(df.make.value_counts().head())

makes = list(df.make.value_counts().head().index)

categorical_variables = [
    'make', 'engine_fuel_type', 'transmission_type', 'driven_wheels',
    'market_category', 'vehicle_size', 'vehicle_style'
]

categories = {}

for c in categorical_variables:
    categories[c] = list(df_train[c].value_counts().head().index)


def prepare_X(df):
    df = df.copy()
    features = base.copy()

    # Car age
    df['age'] = 2017 - df.year
    features.append('age')

    # Number of doors
    for v in [2, 3, 4]:
        df['num_doors_%s' % v] = (
            df.number_of_doors == v
        ).astype('int')

        features.append('num_doors_%s' % v)

    # All categorical variables
    for c, values in categories.items():
        for v in values:
            df['%s_%s' % (c, v)] = (
                df[c] == v
            ).astype('int')

            features.append('%s_%s' % (c, v))

    df_num = df[features]
    df_num = df_num.fillna(0)

    X = df_num.values
    return X, features

# Prepare training data
X_train, _ = prepare_X(df_train)

# Train the model
w0, w = train_linear_regression(X_train, y_train)

# Prepare validation data
X_val, _ = prepare_X(df_val)

# Predict validation prices
y_pred = w0 + X_val.dot(w)

# Calculate RMSE
print("\nRMSE WITH CATEGORICAL VARIABLES:")
print(rmse(y_val, y_pred))

# Check the new matrix dimensions
print("\nTRAINING MATRIX SHAPE:")
print(X_train.shape)

print("\nVALIDATION MATRIX SHAPE:")
print(X_val.shape)
#WEIGHTS
print("\nTRAINED BIAS:")
print(w0)

print("\nTRAINED WEIGHTS:")
print(w)


#TO OUTPUT THE WEIGHTS OF EVERY FEATURE 


# Prepare training data
X_train, feature_names = prepare_X(df_train)

# Train the model
w0, w = train_linear_regression(X_train, y_train)

# Display bias
print("\nBIAS:")
print(w0)

# Display weights with feature names
weights_df = pd.DataFrame({
    'feature': feature_names,
    'weight': w
})

print("\nALL TRAINED WEIGHTS:")
print(weights_df.to_string(index=False))

# Prepare validation data
X_val, _ = prepare_X(df_val)

# Make predictions
y_pred = w0 + X_val.dot(w)

print("\nVALIDATION RMSE:")
print(rmse(y_val, y_pred))

#REGULARIZATION

def train_linear_regression_reg(X, y, r=0.001):
    ones = np.ones(X.shape[0])
    X = np.column_stack([ones, X])
    XTX = X.T.dot(X)
    XTX = XTX + r * np.eye(XTX.shape[0])
    XTX_inv = np.linalg.inv(XTX)
    w_full = XTX_inv.dot(X.T).dot(y)
    return w_full[0], w_full[1:]

X_train, feature_names = prepare_X(df_train)
w0, w = train_linear_regression_reg(X_train, y_train, r=0.001)

X_val, _ = prepare_X(df_val)
y_pred = w0 + X_val.dot(w)
rmse(y_val, y_pred)

print("\nRMSE WITH REGULARIZATION:")
print(rmse(y_val, y_pred))


# 2. Prepare training data
X_train, _ = prepare_X(df_train)

# 3. Train model with regularization
w0, w = train_linear_regression_reg(X_train, y_train, r=0.01)

# 4. Display bias and weights
print("\nREGULARIZED BIAS:")
print(w0)

print("\nREGULARIZED WEIGHTS:")
print(w)

# Display every weight separately
print("\nALL WEIGHTS:")
for i, weight in enumerate(w):
    print(f"Weight {i}: {weight:.6f}")

# 5. Prepare validation data
X_val, _ = prepare_X(df_val)

# 6. Make predictions
y_pred = w0 + X_val.dot(w)

print("\nFIRST 10 PREDICTED LOG-PRICES:")
print(y_pred[:10])

print("\nFIRST 10 ACTUAL LOG-PRICES:")
print(y_val[:10])

# 7. Calculate validation RMSE
print("\nVALIDATION RMSE WITH REGULARIZATION:")
print(rmse(y_val, y_pred))

# 8. Display matrix dimensions
print("\nTRAINING MATRIX SHAPE:")
print(X_train.shape)

print("\nVALIDATION MATRIX SHAPE:")
print(X_val.shape)
