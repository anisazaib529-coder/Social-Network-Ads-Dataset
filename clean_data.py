import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("Social_Network_Ads.csv")

# Display first five rows
print(df.head())

# Dataset information
print(df.info())

# Dataset shape
print("Shape:", df.shape)

# Check missing values
print(df.isnull().sum())

# Check duplicate rows
print("Duplicates:", df.duplicated().sum())

# Statistical summary
print(df.describe())
#
import pandas as pd
import numpy as np

# 1. Load original dataset
df = pd.read_csv("Social_Network_Ads.csv")

print("Original shape:", df.shape)

# 2. Standardize column names
df.columns = df.columns.str.strip()

# 3. Remove unnecessary ID column
if "User ID" in df.columns:
    df.drop(columns=["User ID"], inplace=True)

# 4. Remove duplicate records
df.drop_duplicates(inplace=True)

# 5. Clean text columns
df["Gender"] = df["Gender"].astype("string").str.strip().str.title()

# 6. Convert numeric columns
numeric_columns = ["Age", "EstimatedSalary", "Purchased"]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 7. Handle invalid values
df.loc[~df["Gender"].isin(["Male", "Female"]), "Gender"] = np.nan

df.loc[~df["Age"].between(18, 100), "Age"] = np.nan

df.loc[df["EstimatedSalary"] < 0, "EstimatedSalary"] = np.nan

df.loc[~df["Purchased"].isin([0, 1]), "Purchased"] = np.nan

# 8. Handle missing values
# Median for numerical features
for col in ["Age", "EstimatedSalary"]:
    df[col] = df[col].fillna(df[col].median())

# Mode for categorical feature
df["Gender"] = df["Gender"].fillna(df["Gender"].mode()[0])

# Remove rows with missing target
df.dropna(subset=["Purchased"], inplace=True)

# 9. Convert target to integer
df["Purchased"] = df["Purchased"].astype(int)

# 10. Encode Gender
df["Gender"] = df["Gender"].map({
    "Male": 1,
    "Female": 0
})

# 11. Final validation
print("\n--- CLEANED DATA ---")
print(df.head())

print("\nFinal shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicates:", df.duplicated().sum())

print("\nData types:")
print(df.dtypes)

print("\nTarget distribution:")
print(df["Purchased"].value_counts())

# 12. Save cleaned dataset
df.to_csv("cleaned_data.csv", index=False)

print("\nCleaned dataset saved successfully!")

