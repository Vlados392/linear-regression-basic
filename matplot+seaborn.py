import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv('data.csv')

df.columns = df.columns.str.lower().str.replace(' ', '_')

strings = df.select_dtypes(
    include=['object', 'string', 'str']
).columns

for col in df.columns:
    print(col)
    print(df[col].unique()[:5])
    print(df[col].nunique())
    print()

print(df.msrp.describe())
price_logs = np.log1p(df.msrp)
#sns.histplot(df.msrp, bins=50)
#sns.histplot(df.msrp[df.msrp < 100000], bins=50)
#sns.histplot(price_logs, bins=50)
plt.title("Distribution of Car Prices")
plt.xlabel("Price ($)")
plt.ylabel("Number of Cars")
plt.show()



n = len(df)

n_val = int(n * 0.2)
n_test = int(n * 0.2)
n_train = n - n_val - n_test

print(n, n_train, n_val, n_test)

df_val = df.iloc[:n_val]
df_test = df.iloc[n_val:n_val+n_test]
df_train = df.iloc[n_val+n_test:]

np.random.seed(2)
idx = np.arange(n)
np.random.shuffle(idx)

df_train = df.iloc[idx[:n_train]]
df_val = df.iloc[idx[n_train:n_train+n_val]]
df_test = df.iloc[idx[n_train+n_val:]]

print(df_train)

df_train = df_train.reset_index(drop=True)
df_val = df_val.reset_index(drop=True)
df_test = df_test.reset_index(drop=True)

print("\nTRAINING DATA AFTER INDEX RESET:")
print(df_train.head().to_string())

y_train = np.log1p(df_train.msrp.values)
y_val = np.log1p(df_val.msrp.values)
y_test = np.log1p(df_test.msrp.values)

del df_train['msrp']
del df_val['msrp']
del df_test['msrp']

row_array = df.iloc[9]
print(row_array)