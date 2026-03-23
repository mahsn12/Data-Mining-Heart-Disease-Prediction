import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# Read the CSV file into a DataFrame
data = pd.read_csv('heart.csv')
df = pd.DataFrame(data)

# Part 1 - Data Understanding
print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nStatistics:")
print(df.describe())



# Part 2 - BoxPlots

for column in df.columns:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df[column])
    plt.title(f"Boxplot of {column}")
    plt.show()


# Part 3 - BoxPlots

Quartiles = {}

for col in df.select_dtypes(include=['number']).columns:
    Q1 = df[col].quantile(0.25)
    Q2 = df[col].quantile(0.50)
    Q3 = df[col].quantile(0.75)
    
    IQR = Q3 - Q1
    
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    OutLs_count = ((df[col] < lower) | (df[col] > upper)).sum()

    Quartiles[col] = {
        "Q1": Q1,
        "Q2": Q2,
        "Q3": Q3,
        "IQR": IQR,
        "Lower Bound": lower,
        "Upper Bound": upper,
        "Outliers Count": OutLs_count
    }

    print(f"===== {col} =====")
    for key, value in Quartiles[col].items():
        print(f"{key}: {value}")
    print()

# in outlires , we cant ignore them , we cant remove them because its small data set , a7sn 7al 
# n3ml capping (replace small oulires with lower bound ,replace big oulires with upper bound)
# i left these comments in case someone is intersted
# Part 4 - Capping

df_capped = df.copy()

for col in df.columns:
    if Quartiles[col]["Outliers Count"] == 0:
        continue

    lower = Quartiles[col]["Lower Bound"]
    upper = Quartiles[col]["Upper Bound"]

    df_capped[col] = df_capped[col].clip(lower=lower, upper=upper)

print(df_capped.head())

# Part 5 - correlation

plt.figure(figsize=(12,8))
sns.heatmap(df_capped.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()


# Part 6 - data normailzation

X = df_capped.drop("target", axis=1) # msh hn3ml normalize lel target y3ni (blash zaka2)
y = df_capped["target"] #save target

Zscore_scaler = StandardScaler()

normalized_df = Zscore_scaler.fit_transform(X)
normalized_df = pd.DataFrame(normalized_df,columns=X.columns)

normalized_df["target"] = y

print(normalized_df.head())