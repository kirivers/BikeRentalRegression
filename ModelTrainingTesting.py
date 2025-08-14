import warnings

def fxn():
    warnings.warn("deprecated", DeprecationWarning)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fxn()

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from numpy.linalg import inv
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import r2_score
from LinearRegression import LinearRegression, get_report

# Load the dataset
bike_rental_df = pd.read_csv('./Data/bike_rental.csv')

# Split data into features and labels
bike_rental_X = bike_rental_df.drop(columns=['count', 'registered', 'casual', 'month_num'])
bike_rental_Y = bike_rental_df['count']

# Use OneHot to encode the categorical variables
ohe = OneHotEncoder()
bike_rental_X_transformed = pd.get_dummies(bike_rental_X, dummy_na=False, dtype=float, drop_first=True)

# Plot correlation matrix and drop one of the correlated variables to reduce complexity (temp)
fig, ax = plt.subplots(figsize=(10, 8))

bike_rental_X_numeric = bike_rental_X.drop(columns=['month', 'season', 'holiday', 'weekday', 'working_day', 'weather'])

cor = bike_rental_X_numeric.corr()
sns.heatmap(cor, mask=np.zeros_like(cor, dtype=np.bool_),
            cmap=sns.diverging_palette(220, 10, as_cmap=True),
            square=True, ax=ax)

bike_rental_X_transformed = bike_rental_X_transformed.drop(columns=['temp'])

# Test/train/val split
bike_rental_X_train_val, bike_rental_X_test, bike_rental_y_train_val, bike_rental_y_test = train_test_split(bike_rental_X_transformed, bike_rental_Y, random_state = 26, test_size=0.2, train_size=0.8)
bike_rental_X_train, bike_rental_X_val, bike_rental_y_train, bike_rental_y_val = train_test_split(bike_rental_X_train_val, bike_rental_y_train_val, random_state = 26, test_size=0.25, train_size=0.75)

# Use standard scaler to standardize the columns
ss = StandardScaler()
ss.fit(bike_rental_X_train)
bike_rental_X_test = ss.transform(bike_rental_X_test)
bike_rental_X_train = ss.transform(bike_rental_X_train)
bike_rental_X_val = ss.transform(bike_rental_X_val)

# Adding a column of ones to the feature matrices for the bias term.
bike_rental_X_train = np.hstack([np.ones((bike_rental_X_train.shape[0], 1)), bike_rental_X_train])
bike_rental_X_val = np.hstack([np.ones((bike_rental_X_val.shape[0], 1)), bike_rental_X_val])
bike_rental_X_test = np.hstack([np.ones((bike_rental_X_test.shape[0], 1)), bike_rental_X_test])


# Perform Linear Regression using LR class and get_report
model = LinearRegression(alpha = 0)
model.train(bike_rental_X_train, bike_rental_y_train)

# Make predictions
bike_rental_y_train_prediction = model.predict(bike_rental_X_train)
bike_rental_y_val_prediction = model.predict(bike_rental_X_val)
bike_rental_y_test_prediction = model.predict(bike_rental_X_test)

# Get report
report_train = get_report(bike_rental_y_train_prediction, bike_rental_y_train)
report_val = get_report(bike_rental_y_val_prediction, bike_rental_y_val)
report_test = get_report(bike_rental_y_test_prediction, bike_rental_y_test)

# Get R^2
r2_pred_train = r2_score(bike_rental_y_train, bike_rental_y_train_prediction)
r2_pred_val = r2_score(bike_rental_y_val, bike_rental_y_val_prediction)
r2_pred_test = r2_score(bike_rental_y_test, bike_rental_y_test_prediction)

# Print results
[(report_train, r2_pred_train), (report_val, r2_pred_val), (report_test, r2_pred_test)]

# Create a baseline using the means and compare results

# Init pd of mean values only
bike_rental_y_baseline = pd.Series(bike_rental_y_train.mean()).repeat(bike_rental_y_train_prediction.size)

# Get reports for baseline
report_base_train = get_report(bike_rental_y_baseline, bike_rental_y_train)
report_base_val = get_report(bike_rental_y_baseline, bike_rental_y_val)
report_base_test = get_report(bike_rental_y_baseline, bike_rental_y_test)

# Get R^2 for baseline
r2_base_train = r2_score(report_base_train['Actual'], report_base_train['Prediction'])
r2_base_val = r2_score(report_base_val['Actual'], report_base_val['Prediction'])
r2_base_test = r2_score(report_base_test['Actual'], report_base_test['Prediction'])

# Print results
[(report_base_train, r2_base_train), (report_base_val, r2_base_val), (report_base_test, r2_base_test)]

# Model interpretation
fig, ax = plt.subplots()

labels = ['bias term']
for l in bike_rental_X_transformed.columns:
    labels.append(l)

ax.barh(labels, model.w)


# Now, performing ridge regression, sweeping for alpha values. Plot overtraining
# Grid
logspace = np.logspace(-5, 1, 20)

# Init df
df_a = pd.DataFrame(data = {'alpha':[], 'train':[], 'val':[]})

# Iterate logspace, train models
for a in logspace:
    model = LinearRegression(alpha = a)
    model.train(bike_rental_X_train, bike_rental_y_train)
    bike_rental_y_train_alpha_prediction = model.predict(bike_rental_X_train)
    bike_rental_y_val_alpha_prediction = model.predict(bike_rental_X_val)

    r2_pred_alpha_train = r2_score(bike_rental_y_train, bike_rental_y_train_alpha_prediction)
    r2_pred_alpha_val = r2_score(bike_rental_y_val, bike_rental_y_val_alpha_prediction)

    df_a.loc[a] = [a, r2_pred_alpha_train, r2_pred_alpha_val]

# Plot the over-training
fig, ax = plt.subplots()

ax.plot(df_a['alpha'], df_a['train'], label='training data')
ax.plot(df_a['alpha'], df_a['val'], label='validation data')
leg = plt.legend(loc='lower left')
ax.set_xscale('log')