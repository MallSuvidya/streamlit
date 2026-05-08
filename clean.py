import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("Social_Network_Ads.csv")

print("Original Dataset")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

df.dropna(inplace=True)

df.drop_duplicates(inplace=True)

df.columns = df.columns.str.strip()

label_encoder = LabelEncoder()

categorical_columns = df.select_dtypes(include=['object']).columns

for col in categorical_columns:
    df[col] = label_encoder.fit_transform(df[col])

print("\nCategorical Columns Converted to Numeric")
print(df.head())

print("\nData Types")
print(df.dtypes)

df.to_csv("Cleaned_Social_Network_Ads.csv", index=False)

print("\nCleaned dataset saved successfully!")