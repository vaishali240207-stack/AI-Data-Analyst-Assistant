import pandas as pd
import matplotlib.pyplot as plt
import os

print("="*60)
print("AI DATA ANALYST ASSISTANT")
print("="*60)

# Create folders
os.makedirs("outputs", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# Load dataset
df = pd.read_csv("data/cleaned_churn_data.csv")

print("\nDataset Loaded Successfully!")

print("\nRows:", df.shape[0])
print("Columns:", df.shape[1])

print("\nColumn Names:")
print(df.columns.tolist())
# ==========================================
# DATA PROFILING
# ==========================================

print("\n" + "="*60)
print("DATA PROFILING")
print("="*60)

print("\nDataset Shape:")
print(df.shape)

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nSummary Statistics:")
print(df.describe(include="all"))
# ==========================================
# AUTOMATIC DATA CLEANING
# ==========================================

print("\nCleaning Dataset...")

# Remove duplicate rows
df.drop_duplicates(inplace=True)

# Fill missing values
for col in df.columns:

    if df[col].dtype == "object":
        df[col] = df[col].fillna(df[col].mode()[0])

    else:
        df[col] = df[col].fillna(df[col].median())

print("Cleaning Completed!")

# Save cleaned dataset
df.to_csv("reports/cleaned_dataset.csv", index=False)

print("Cleaned dataset saved.")
# ==========================================
# AUTOMATIC VISUALIZATION
# ==========================================

print("\nGenerating Charts...")

import numpy as np

numeric_columns = df.select_dtypes(include=np.number).columns

for col in numeric_columns:

    plt.figure(figsize=(6,4))

    plt.hist(df[col], bins=20)

    plt.title(col)

    plt.tight_layout()

    plt.savefig(f"outputs/{col}.png")

    plt.close()

print("Charts Generated Successfully!")
# ==========================================
# AI INSIGHTS
# ==========================================

print("\nGenerating AI Insights...")

report = []

report.append("AI DATA ANALYST REPORT")
report.append("="*50)

report.append(f"\nRows : {df.shape[0]}")
report.append(f"Columns : {df.shape[1]}")

report.append("\nMissing Values")

report.append(str(df.isnull().sum()))

report.append("\nSummary")

report.append(str(df.describe(include="all")))

with open("reports/analysis_report.txt","w") as file:

    file.write("\n".join(report))

print("Report Generated!")
print("\nBusiness Insights")

for col in numeric_columns:

    print(f"\n{col}")

    print("Average :", round(df[col].mean(),2))

    print("Maximum :", df[col].max())

    print("Minimum :", df[col].min())
    print("\n" + "="*60)
print("ANALYSIS COMPLETED SUCCESSFULLY")
print("="*60)

print("\nFiles Generated:")

print("✔ Cleaned Dataset")

print("✔ Charts")

print("✔ Analysis Report")

print("✔ Business Insights")

print("\nThank you for using AI Data Analyst Assistant!")
# ==========================================
# AI RECOMMENDATION ENGINE
# ==========================================

print("\n" + "="*60)
print("AI RECOMMENDATIONS")
print("="*60)

recommendations = []

# Missing values
missing = df.isnull().sum()

for col in missing.index:
    if missing[col] > 0:
        recommendations.append(
            f"⚠ Column '{col}' contains {missing[col]} missing values."
        )

# Duplicate rows
duplicates = df.duplicated().sum()

if duplicates > 0:
    recommendations.append(
        f"⚠ Dataset contains {duplicates} duplicate rows."
    )

# High cardinality columns
for col in df.select_dtypes(include="object").columns:

    if df[col].nunique() > 20:

        recommendations.append(
            f"💡 '{col}' has many unique values ({df[col].nunique()}). Consider grouping categories."
        )

# Numeric outlier warning (simple IQR method)
for col in numeric_columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    outliers = df[
        (df[col] < (Q1 - 1.5 * IQR)) |
        (df[col] > (Q3 + 1.5 * IQR))
    ]

    if len(outliers) > 0:
        recommendations.append(
            f"📈 '{col}' contains {len(outliers)} potential outliers."
        )

if len(recommendations) == 0:
    recommendations.append("✅ No major data quality issues detected.")

print()

for rec in recommendations:
    print(rec)

with open("reports/ai_recommendations.txt", "w", encoding="utf-8") as file:
    for rec in recommendations:
        file.write(rec + "\n")

print("\nAI Recommendations saved successfully!")