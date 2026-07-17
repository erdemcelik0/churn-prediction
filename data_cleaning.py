import pandas as pd

pd.set_option('display.max_columns', None)

train_df = pd.read_excel('train.xlsx')
print("Raw data shape before cleaning:", train_df.shape)

# 'Unnamed: 20' is completely empty; 'user_id' carries no signal for the model.
train_df = train_df.drop(columns=['Unnamed: 20', 'user_id'])

# Fill missing categorical (text) values with 'Unknown'
train_df['device_brand'] = train_df['device_brand'].fillna('Unknown')
train_df['device_model'] = train_df['device_model'].fillna('Unknown')

# Impute the numeric ecpi column with its median
train_df['ecpi'] = train_df['ecpi'].fillna(train_df['ecpi'].median())

# Drop nonsensical rows where totalPowerUp is negative
train_df = train_df[train_df['totalPowerUp'] >= 0]

# Drop records with zero seconds spent in-game
train_df = train_df[train_df['duration'] > 0]

# Drop players who cleared 1000+ levels in a week (bot/cheater filtering)
train_df = train_df[train_df['lvl_no'] < 1000]

# The date column was parsed as text; convert it to a proper datetime
train_df['attribution_event_timestamp'] = pd.to_datetime(train_df['attribution_event_timestamp'])

# Post-cleaning sanity check
print("\n--- Dataset After Cleaning ---")
print("New shape:", train_df.shape)
print("Missing value (NaN) count:", train_df.isna().sum().sum())
print("\nSummary of cleaned numeric columns:")
print(train_df[['lvl_no', 'duration', 'totalPowerUp', 'current_gold']].describe())

# Save the cleaned dataset
train_df.to_excel('cleaned_train.xlsx', index=False)
print("\nCleaned data saved successfully as 'cleaned_train.xlsx'!")
