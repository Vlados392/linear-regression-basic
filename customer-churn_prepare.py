import pandas as pd
import numpy as np
from sklearn.metrics import mutual_info_score
from sklearn.model_selection import train_test_split

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("customer_churn.csv")
print(df.head())

df.columns = df.columns.str.lower().str.replace(" ", "_")
categorical_columns = list(df.dtypes[df.dtypes == "string"].index)
print(df.head())

for c in categorical_columns:
    df[c] = df[c].str.lower().str.replace(" ", "_")

print("\nCATEGORICAL COLUMNS:")    
print(categorical_columns)    

print(df.dtypes)

tc = pd.to_numeric(df.totalcharges, errors='coerce')
print("\nTOTAL CHARGES TO NUMERIC:")
print(df.dtypes)

print("\nNULL VALUES IN TOTAL CHARGES:")
print(tc.isnull().sum())

print("\n11 NULL VALUES IN TOTAL CHARGES:")
print(df[tc.isnull()][['customerid', 'totalcharges']])

df.totalcharges = pd.to_numeric(df.totalcharges, errors='coerce')
df.totalcharges = df.totalcharges.fillna(0)
print("\nCheck if there any null values:")
print(df[tc.isnull()][['customerid', 'totalcharges']])

#Turning churn column into binary
df.churn = (df.churn == "yes").astype(int)
print("\nCHURN COLUMN TO BINARY:")
print(df.churn.head())

df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=1)
df_train, df_val = train_test_split(df_full_train, test_size=0.25, random_state=1)
print("\nChecking the sizes of split dataframes:")
print(len(df_full_train), len(df_train), len(df_val), len(df_test))

df_train = df_train.reset_index(drop=True)
df_val = df_val.reset_index(drop=True)
df_test = df_test.reset_index(drop=True)

y_train = df_train.churn.values
y_val = df_val.churn.values
y_test = df_test.churn.values

del df_train['churn']
del df_val['churn']
del df_test['churn']

#Checking if the churn column has been removed from the dataframes
print("\nChecking if the churn column has been removed from the dataframes:")
print(df_train.head())

df_full_train = df_full_train.reset_index(drop=True)
if_is_null = df_full_train.isnull().sum()
print(if_is_null)

print("\nValue counts of churn column in full training set:")
print(df_full_train.churn.value_counts(normalize=True))

#Computing the churn rate: the mean
print("\nChurn rate in full training set:")
global_churn_rate = df_full_train.churn.mean()
print(global_churn_rate)

#Categorical

categorical = [
    'gender',
    'seniorcitizen',
    'partner',
    'dependents',
    'phoneservice',
    'multiplelines',
    'internetservice',
    'onlinesecurity',
    'onlinebackup',
    'deviceprotection',
    'techsupport',
    'streamingtv',
    'streamingmovies',
    'contract',
    'paperlessbilling',
    'paymentmethod',
]

print("\nUnique values in categorical columns:")
print(df_full_train[categorical].nunique())

#Looking for important features

partner_no_partner = df_full_train.partner.value_counts()
print(partner_no_partner)
print("\nChurn rate for customers with and without a partner:")
churn_partner = df_full_train[df_full_train.partner == 'yes'].churn.mean()
churn_no_partner = df_full_train[df_full_train.partner == 'no'].churn.mean()

print(churn_partner, churn_no_partner)

#Calculaing the risk ratio

print("\nRisk ratio for churn rate of customers with and without a partner:")
risk_ratio_nopartner = churn_partner / global_churn_rate
risk_ratio_partner = churn_no_partner / global_churn_rate
print(risk_ratio_nopartner, risk_ratio_partner)

for column in categorical:
    df_group = df_full_train.groupby(column).churn.agg(['mean', 'count'])

    df_group['diff'] = df_group['mean'] - global_churn_rate
    df_group['risk'] = df_group['mean'] / global_churn_rate

    print(f"\n{column}:")
    print(df_group)

#Scikit-learn mutual_info_score function

for_contract = mutual_info_score(df_full_train.churn, df_full_train.contract)
print("\For CONTRACT:")
print(for_contract)

for_gender = mutual_info_score(df_full_train.churn, df_full_train.gender)
print("\nFor GENDER:")
print(for_gender)

for_partner = mutual_info_score(df_full_train.partner, df_full_train.churn)
print("\nFor PARTNER:")
print(for_partner)

def mutual_info_churn_score(series):
    return mutual_info_score(series, df_full_train.churn)

mi = df_full_train[categorical].apply(mutual_info_churn_score)
print("\nMutual information scores for categorical columns:")
print(mi.sort_values(ascending=False))


#Pearson correlation coefficient

numerical = [
    'tenure',
    'monthlycharges',
    'totalcharges',
]
print("\nPearson correlation coefficients for numerical columns:")
print(df_full_train[numerical].corrwith(df_full_train.churn))
print("\nCHURN RATE BY TENURE GROUP:")
print("\nMaximum tenure:")
print(df_full_train.tenure.max())
print("\nFor tenure of less than 2 months:" + str(df_full_train[df_full_train.tenure <= 2].churn.mean()))
print("\nFor tenure of less than 12 months:" + str(df_full_train[df_full_train.tenure <= 12].churn.mean()))
print("\nFor tenure of more than 12 months:" + str(df_full_train[df_full_train.tenure > 12].churn.mean()))

print("\nCHURN RATE BY MONTHLY CHARGES GROUP:")
print("\nMonthly charges less than 20:" + str(df_full_train[df_full_train.monthlycharges <= 20].churn.mean()))
print("\nMonthly charges more than 20:" + str(df_full_train[(df_full_train.monthlycharges > 20) & (df_full_train.monthlycharges <= 50)].churn.mean()))
print("\nMonthly charges more than 50:" + str(df_full_train[df_full_train.monthlycharges > 50].churn.mean()))

#DictVectorizer

dv = DictVectorizer(sparse=False)
train_dict = df_train[categorical + numerical].to_dict(orient='records')
X_train = dv.fit_transform(train_dict)

print("\nFeature names by DictVectorizer:")
print(dv.get_feature_names_out())
print("\nShape of training matrix:")
print(X_train.shape)

#Sigmoid logistic regression function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

model = LogisticRegression(solver="liblinear")
model.fit(X_train, y_train)
w0 = model.intercept_[0]
w = model.coef_[0]
print("\nResult of training the model (intercept + weights):")
print(model)

def logistic_regression(xi):
    score = w0

    for j in range(len(w)):
        score += xi[j] * w[j]

        return sigmoid(score)

val_dict = df_val[categorical + numerical].to_dict(orient='records')
X_val = dv.transform(val_dict)
print("\nTransformed X matrix using the DictVectorizer:")
print(X_val)

y_pred = np.array([logistic_regression(xi) for xi in X_val])
print("\nY array for each customer:")
print(y_pred)







