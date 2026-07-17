import pandas as pd
import numpy as np

# Show all columns when printing dataframes
pd.set_option('display.max_columns', None)

# 1. LOAD THE CLEANED DATA
df = pd.read_excel('cleaned_train.xlsx')
print("Shape before feature engineering:", df.shape)

# 2. MAKE THE DATETIME COLUMN MODEL-READABLE
# Models can't consume a raw datetime object, so extract the useful
# 'hour' and 'day of week' components instead.
df['attribution_event_timestamp'] = pd.to_datetime(df['attribution_event_timestamp'])
df['reg_day_of_week'] = df['attribution_event_timestamp'].dt.dayofweek  # 0: Mon, 6: Sun
df['reg_hour'] = df['attribution_event_timestamp'].dt.hour
df = df.drop(columns=['attribution_event_timestamp'])  # drop the raw column

# 3. DERIVED FEATURES / RATIOS
# 3.1. Struggle metrics (time and hints spent per level)
# Note: +0.00001 in denominators guards against division by zero.
df['time_per_level'] = df['duration'] / (df['lvl_no'] + 0.00001)
df['total_hints'] = df['hint1_cnt'] + df['hint2_cnt'] + df['hint3_cnt']
df['hints_per_level'] = df['total_hints'] / (df['lvl_no'] + 0.00001)

# 3.2. Ad fatigue & engagement
df['total_forced_ads'] = df['banner_impr'] + df['inter_impr']
df['forced_ad_density'] = df['total_forced_ads'] / (df['duration'] + 0.00001)  # forced ads per second
# Share of opt-in (rewarded) ads among all ads watched
df['rewarded_ad_ratio'] = df['rewarded_impr'] / (df['total_forced_ads'] + df['rewarded_impr'] + 0.00001)

# 4. LOG TRANSFORM FOR EXTREME OUTLIERS
# Heavily right-skewed numeric columns are smoothed with log(x+1) so their
# huge values don't mislead the models.
cols_to_log = ['current_gold', 'totalPowerUp', 'bonus_cnt', 'duration']
for col in cols_to_log:
    df[col + '_log'] = np.log1p(df[col])
    # Drop the original column so the raw values don't confuse the model.
    df = df.drop(columns=[col])

# 5. AVOID THE CURSE OF DIMENSIONALITY IN CATEGORICALS
# device_brand and device_model have many distinct values; keep only the
# most popular ones and fold the rest into 'Other'.
top_10_brands = df['device_brand'].value_counts().nlargest(10).index
df['device_brand'] = df['device_brand'].where(df['device_brand'].isin(top_10_brands), 'Other')

top_20_models = df['device_model'].value_counts().nlargest(20).index
df['device_model'] = df['device_model'].where(df['device_model'].isin(top_20_models), 'Other')

# 6. ONE-HOT ENCODE CATEGORICAL COLUMNS
categorical_cols = ['device_brand', 'device_model', 'os', 'lang', 'campaignid', 'partnerid']

# campaignid and partnerid look numeric but are really categorical IDs:
df['campaignid'] = df['campaignid'].astype(str)
df['partnerid'] = df['partnerid'].astype(str)

df = pd.get_dummies(df, columns=categorical_cols)

# 7. SAVE THE PREPARED DATA
# Move the target column 'churn' to the end for readability
if 'churn' in df.columns:
    churn_col = df.pop('churn')
    df['churn'] = churn_col

df.to_excel('fe_train.xlsx', index=False)
print("\n--- Data After Feature Engineering ---")
print("New shape:", df.shape)
print("\nData saved successfully as 'fe_train.xlsx' — ready for modeling!")
