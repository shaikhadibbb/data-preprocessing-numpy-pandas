# Data Preprocessing using NumPy & Pandas
# Assignment 2

import numpy as np
import pandas as pd

# loading the dataset
df = pd.read_csv("student_data.csv")

# =====================
# Part 1 - NumPy Operations
# =====================

print("--- Part 1: NumPy Operations ---\n")

# creating numpy array from math_score column
math_scores = np.array(df['math_score'].dropna())
print("Math scores array:")
print(math_scores)

# mean, median, max, min
mean = np.mean(math_scores)
median = np.median(math_scores)
max_val = np.max(math_scores)
min_val = np.min(math_scores)

print(f"\nMean: {mean}")
print(f"Median: {median}")
print(f"Max: {max_val}")
print(f"Min: {min_val}")

# normalizing the scores (min-max normalization)
normalized = (math_scores - min_val) / (max_val - min_val)
print("\nNormalized math scores:")
print(np.round(normalized, 4))


# =====================
# Part 2 - Pandas Exploration
# =====================

print("\n--- Part 2: Pandas Exploration ---\n")

# first 5 rows
print("First 5 rows:")
print(df.head())

# data types
print("\nData types:")
print(df.dtypes)

# missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# students with attendance below 70%
print("\nStudents with attendance < 70%:")
low_att = df[df['attendance'] < 70]
print(low_att[['student_id', 'name', 'attendance']])


# =====================
# Part 3 - Data Preprocessing
# =====================

print("\n--- Part 3: Data Preprocessing ---\n")

# 3.1 handling missing values
print("Missing values before handling:")
print(df.isnull().sum())

# filling missing numeric values with mean
df['math_score'] = df['math_score'].fillna(df['math_score'].mean())
df['science_score'] = df['science_score'].fillna(df['science_score'].mean())
df['english_score'] = df['english_score'].fillna(df['english_score'].mean())

print("\nAfter filling missing values:")
print(df.isnull().sum())

# 3.2 & 3.3 converting exam_date to datetime
print("\nexam_date before conversion:")
print(df['exam_date'].head())
print("Type:", df['exam_date'].dtype)

df['exam_date'] = pd.to_datetime(df['exam_date'], format='mixed', dayfirst=False)

print("\nexam_date after conversion:")
print(df['exam_date'].head())
print("Type:", df['exam_date'].dtype)

# 3.4 detecting outliers using IQR method
print("\nOutlier detection (IQR method):")

for col in ['math_score', 'science_score']:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    print(f"\n{col}:")
    print(f"  Q1={q1}, Q3={q3}, IQR={iqr}")
    print(f"  Lower bound={lower}, Upper bound={upper}")
    print(f"  Outliers found: {len(outliers)}")
    
    if len(outliers) > 0:
        print(f"  Outlier values: {list(outliers[col])}")
        # capping the outliers
        df[col] = df[col].clip(lower, upper)
        print(f"  Outliers have been capped.")

# 3.5 removing duplicates
# checking duplicates based on name and gender since student_id can be different
duplicates = df.duplicated(subset=['name', 'gender'], keep='first').sum()
print(f"\nDuplicate rows found: {duplicates}")
df = df.drop_duplicates(subset=['name', 'gender'], keep='first')
df = df.reset_index(drop=True)
print("Shape after removing duplicates:", df.shape)


# =====================
# Part 4 - Data Analysis
# =====================

print("\n--- Part 4: Data Analysis ---\n")

# creating average_score column
df['average_score'] = (df['math_score'] + df['science_score'] + df['english_score']) / 3
df['average_score'] = round(df['average_score'], 2)

print("Dataset with average_score:")
print(df[['name', 'math_score', 'science_score', 'english_score', 'average_score']].head(10))

# top 5 students
print("\nTop 5 students by average score:")
top5 = df.nlargest(5, 'average_score')
print(top5[['name', 'average_score']])

# correlation between attendance and marks
print("\nCorrelation between attendance and marks:")
print(f"Attendance vs Math: {df['attendance'].corr(df['math_score']):.4f}")
print(f"Attendance vs Science: {df['attendance'].corr(df['science_score']):.4f}")
print(f"Attendance vs English: {df['attendance'].corr(df['english_score']):.4f}")

# group by gender
print("\nAverage marks by gender:")
gender_avg = df.groupby('gender')[['math_score', 'science_score', 'english_score']].mean()
print(round(gender_avg, 2))

print("\nDone!")
