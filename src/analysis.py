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