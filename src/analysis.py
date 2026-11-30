# Q5 (Boolean Masking & Outlier Isolation):
# 4.4 Compute vectorized statistical metrics (e.g., Z-scores, deviations from historical mean) on your arrays.
# 4.5 Construct compound boolean masks using bitwise operators (&, |, ~) to isolate multivariate anomalies.
# 4.6 Compare the masked subset against domain threshold rules using Python set operations to verify exact match.
# 4.7 Print the exact count and percentage of flagged anomalous samples.
#ANSWERS
#4.4

import numpy as np

data=np.array([10,12,11,13,14,15,50,11,60])

m=np.mean(data)
std= np.std(data)

z_scores=(data-m)/std
deviations=data-m

print("Mean:",m)
print("standard deviation:",std)
print("z scores:",z_scores)
print("deviations:", deviations)


#4.5
# contrsuting boolen masks

mask1=np.abs(z_scores)>2
mask2=data>30

anomaly=mask1|mask2

print("Anomaly Mask:",anomaly)
print("Anomalous Values:",data[anomaly])


#4.6
#constructin masked subset

anomalies=set(data[anomaly])
threshold_anomalies=set(data[data > 30])

print("Detected anomalies:",anomalies)
print("Threshold anomalies:",threshold_anomalies)

if anomalies==threshold_anomalies:
    print("Both sets match")
else:
    print("Both sets do not match")


#4.7
#Exact count

count =np.sum(anomaly)
percentage=(count / len(data)) * 100

print("Number of Anomalies:",count)
print("Percentage of Anomalies:",percentage)


# Q6 (First-Principles Ordinary Least Squares Regression):
# 4.8 Formulate your design matrix X (including an intercept column of ones) and target vector y.
# 4.9 Estimate parameters beta using first-principles matrix equations (X^T X)^(-1) X^T y or np.linalg.lstsq.
# 4.10 Compute predicted values y_pred using matrix multiplication (@).
# 4.11 Calculate Residual Sum of Squares (RSS), Total Sum of Squares (TSS), and the R^2 coefficient of determination.
# 4.12 Print the parameter estimates (intercept, slopes) and document the statistical interpretation.
# 4.13 Git Milestone 4 Action: Extract mathematical methods to the appropriate .py file, commit, and merge PR.

#4.8
X=np.array([[1, 1],
             [1, 2],
             [1, 3],
             [1, 4],
             [1, 5]])

y=np.array([3, 5, 7, 9, 11])


#4.9
beta=np.linalg.lstsq(X,y,rcond=None)[0]
print("beta values:",beta)

#4.10

y_pred=X@beta
print("Predicted values:",y_pred)

#4.11

RSS=np.sum((y-y_pred)**2)
TSS=np.sum((y-np.mean(y))**2)
R2=1-(RSS/TSS)
print("RSS:",RSS)
print("TSS:",TSS)
print("R2:",R2)

#4.12

print("Intercept:",beta[0])
print("Slope:",beta[1])




# Q7 (Rolling Window Envelopes & Baseline Tracking):
# 5.1 Load your clean dataset into a Pandas DataFrame and set up proper datetime/sequential indexing.
# 5.2 Compute rolling statistics (e.g., rolling median, rolling IQR envelope) across specified window intervals.
# 5.3 Define upper and lower anomaly thresholds based on the rolling envelope.
# 5.4 Identify and flag transient spikes exceeding the baseline bounds.



import pandas as pd
import numpy as np

# 5.1

data=pd.DataFrame({'Temperature': [25, 26, 25, 27, 26, 50, 27, 26, 28, 25]})

data.index=pd.date_range('2026-01-01', periods=10, freq='D')

print("Original Data:")
print(data)

# 5.2

data['Median'] = data['Temperature'].rolling(window=3).median()
Q1=data['Temperature'].rolling(window=3).quantile(0.25)
Q3=data['Temperature'].rolling(window=3).quantile(0.75)
IQR = Q3 - Q1

# 5.3
data['Upper'] = data['Median'] + 1.5 * IQR
data['Lower'] = data['Median'] - 1.5 * IQR

# 5.4
data['Anomaly'] = (
    (data['Temperature'] > data['Upper']) |
    (data['Temperature'] < data['Lower'])
)
print("Rolling Window Results:")
print(data)

print("Detected Spikes:")
print(data[data['Anomaly']])


# Q8 (Discretization & Pivot Table Synthesis):
# 5.5 Discretize continuous predictor variables into domain-specific categorical bins using pd.cut() or pd.qcut().
# 5.6 Build a 2D pivot table using pd.pivot_table() with marginal grand totals (margins=True).
# 5.7 Flatten any resulting MultiIndex columns into clean, descriptive snake_case strings.
# 5.8 Display the pivot table and summarize the risk/distribution patterns.


#sample data
data = pd.DataFrame({
    'Temperature': [20, 25, 30, 35, 40, 22, 28, 33, 38, 24, 31, 42],
    'Humidity':    [40, 50, 60, 70, 80, 45, 55, 65, 75, 48, 68, 85],
    'Risk_Score':  [1, 2, 3, 4, 5, 1, 2, 3, 4, 2, 3, 5]
})

# 5.5 

data['Temperature_Category'] = pd.cut(
    data['Temperature'],
    bins=[0, 25, 35, 50],
    labels=['Low', 'Medium', 'High']
)

data['Humidity_Category'] = pd.cut(
    data['Humidity'],
    bins=[0, 50, 70, 100],
    labels=['Low', 'Medium', 'High']
)

# 5.6

pivot = pd.pivot_table(
    data,
    index='Temperature_Category',
    columns='Humidity_Category',
    values='Risk_Score',
    aggfunc=['mean', 'count'],
    margins=True
)

# 5.7 

pivot.columns = [
    '_'.join(str(item) for item in col if str(item) != '').lower()
    for col in pivot.columns
]

print("Pivot Table:")
print(pivot)

# 5.8
print("Categorized Data:")
print(data)