# Task 1 & 2: Data Analysis
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# ========================
# Load dataset with error handling
# ========================
try:
    iris_data = load_iris(as_frame=True)
    df = iris_data.frame
    df['species'] = df['target'].map(dict(zip(range(3), iris_data.target_names)))
except Exception as e:
    print("Error loading dataset:", e)
    df = pd.DataFrame()  # fallback empty DataFrame

# ========================
# Basic Statistics
# ========================
print("Basic Statistics:\n")
print(df.describe())   # mean, std, min, max, quartiles

# ========================
# Grouping & Aggregation
# ========================
print("\nAverage petal length per species:\n")
print(df.groupby('species')['petal length (cm)'].mean())

# ========================
# Patterns / Insights
# ========================
# Example insights:
# - Versicolor has intermediate petal/sepal sizes
# - Virginica tends to have the largest petals
# - Setosa has the smallest overall measurements
