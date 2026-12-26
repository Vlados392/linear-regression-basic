import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error

df = pd.read_csv('chicago_taxi_train.csv')
print(df.head())

print(df.dtypes)

numeric_df = df.select_dtypes(include='number')
print("\nNumeric columns:")
print(numeric_df)

training_df = df[['TRIP_MILES', 'TRIP_SECONDS', 'FARE', 'COMPANY', 'PAYMENT_TYPE', 'TIP_RATE']]
print(training_df)
print(training_df.dtypes)

numeric_train_df = training_df.select_dtypes(include='number')
print("\nNumeric training columns:")
print(numeric_train_df)


max_fare = training_df['FARE'].max()
print("\nMaximum fare:")
print(max_fare)

mean_distance = training_df['TRIP_MILES'].mean()
print("\nMean distance across all trips:")
print(mean_distance)

num_of_companies = training_df['COMPANY'].nunique()
print("\nNumber of companies:")
print(num_of_companies)

most_frequent_paymenttype = training_df['PAYMENT_TYPE'].value_counts().idxmax()
print("\nMost frequent payment type:")
print(most_frequent_paymenttype)

missing_values = training_df.isnull().sum()
print("\nMissing values:")
print(missing_values)

correlation = training_df.corr(numeric_only=True)
print("\nCorrelation between numeric:")
print(correlation)

visualizer = px.scatter_matrix(training_df, dimensions=["FARE", "TRIP_MILES", "TRIP_SECONDS"])
#visualizer.show()


X = training_df[['TRIP_MILES', 'TRIP_SECONDS']]
y = training_df['FARE']

X_train_tmp, X_test, y_train_tmp, y_test = train_test_split(
    X,  y,
    test_size=0.2,
    random_state=1
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_tmp, y_train_tmp,
    test_size=0.25,
    random_state=1
)
print(f"Training rows: {len(X_train)}")
print(f"Validation rows: {len(X_val)}")
print(f"Testing rows: {len(X_test)}")

model = LinearRegression()
model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)
y_val_pred = model.predict(X_val)

train_rmse = root_mean_squared_error(y_train, y_train_pred)
val_rmse = root_mean_squared_error(y_val, y_val_pred)

print(f"Training RMSE: ${train_rmse:.2f}")
print(f"Validation RMSE: ${val_rmse:.2f}")

print("\nIntercept:", model.intercept_)
print("Coefficients:", model.coef_)

results = pd.DataFrame({
    'actual_fare': y_val,
    'predicted_fare': y_val_pred
})

print("\nActual and predicted validation fares:")
print(results.head(10))

y_test_pred = model.predict(X_test)

test_rmse = root_mean_squared_error(y_test, y_test_pred)
print(f"\nTest RMSE: ${test_rmse:.2f}")

test_results = pd.DataFrame({
    'actual_fare': y_test,
    'predicted_fare': y_test_pred
})

print("\nActual and predicted test fares:")
print(test_results.head(10))




