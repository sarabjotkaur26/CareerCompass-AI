import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "career_dataset.csv"
)

df = pd.read_csv(DATASET_PATH)

print("\n===================================")
print("DATASET CHECK")
print("===================================")

print("\nColumns:")
print(df.columns.tolist())

print("\nInternship datatype:")
print(df["Internship"].dtype)

print("\nInternship values:")
print(df["Internship"].unique())

print("\nInternship value counts:")
print(df["Internship"].value_counts())

print("\n-----------------------------------")

print("\nGender datatype:")
print(df["Gender"].dtype)

print("\nGender values:")
print(df["Gender"].unique())

print("\n-----------------------------------")

print("\nAptitude datatype:")
print(df["Aptitude_Level"].dtype)

print("\nAptitude values:")
print(df["Aptitude_Level"].unique())

print("\n===================================")