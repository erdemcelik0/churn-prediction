import pandas as pd

pd.set_option('display.max_columns', None)

train_df = pd.read_excel('train.xlsx')

print("--- Dataset Shape ---")
print(train_df.shape)

print("\n--- First 5 Rows ---")
print(train_df.head())

print("\n--- Column Dtypes ---")
print(train_df.dtypes)

print("\n--- Missing Values per Column ---")
print(train_df.isna().sum())

print("\n--- Summary Statistics of Numeric Columns ---")
print(train_df.describe())
