import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

pd.set_option('display.max_columns', None)

# The cleaning + feature engineering steps are duplicated from
# data_cleaning.py / feature_engineering.py with minor adjustments so the
# test set goes through the exact same transformations.
train_df = pd.read_excel('test_without_answers.xlsx')
print("Raw data shape before cleaning:", train_df.shape)

# Fill missing categorical (text) values with 'Unknown'
train_df['device_brand'] = train_df['device_brand'].fillna('Unknown')
train_df['device_model'] = train_df['device_model'].fillna('Unknown')

# Impute the numeric ecpi column with its median
train_df['ecpi'] = train_df['ecpi'].fillna(train_df['ecpi'].median())

# The date column was parsed as text; convert it to a proper datetime
train_df['attribution_event_timestamp'] = pd.to_datetime(train_df['attribution_event_timestamp'])

df = train_df
print("Shape before feature engineering:", df.shape)

# 2. MAKE THE DATETIME COLUMN MODEL-READABLE
# Models can't consume a raw datetime object, so extract the useful
# 'hour' and 'day of week' components instead.
df['attribution_event_timestamp'] = pd.to_datetime(df['attribution_event_timestamp'])
df['reg_day_of_week'] = df['attribution_event_timestamp'].dt.dayofweek  # 0: Mon, 6: Sun
df['reg_hour'] = df['attribution_event_timestamp'].dt.hour
df = df.drop(columns=['attribution_event_timestamp', 'country'])  # drop the raw columns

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

print("\n--- Data After Feature Engineering ---")
print("New shape:", df.shape)
print("\nData is ready for modeling!")


print("\n" + "=" * 80)
print("       COMPETITION SUBMISSION PIPELINE")
print("=" * 80)

# =============================================================================
# 1. LOAD TRAINING DATA AND TRAIN THE CHAMPION MODEL
# =============================================================================
train_df = pd.read_excel('fe_train.xlsx')
y_train = train_df['churn']
X_train = train_df.drop(columns=['churn'])

print("2. Scaling training data...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

print("3. Training the best model (Random Forest)...")
# Champion model, using the parameters selected in models.py
best_model = RandomForestClassifier(
    n_estimators=50,
    max_depth=None,
    class_weight='balanced',
    n_jobs=-1,
    random_state=42
)
best_model.fit(X_train_scaled, y_train)


# =============================================================================
# 2. LOAD THE TEST DATA
# =============================================================================
test_df_raw = df

# Keep user ids so they can sit next to the predictions in the output file
test_user_ids = test_df_raw['user_id']
test_df = test_df_raw.copy()

# One-hot encode any remaining categorical columns
X_test = pd.get_dummies(test_df, drop_first=False)

# =============================================================================
# 3. ALIGN COLUMNS AND PREDICT
# =============================================================================
print("5. Aligning test columns with the training set...")
# Categorical columns absent from the test set are filled with 0 so the
# test matrix matches X_train column-for-column.
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

print("6. Scaling test data...")
# transform() only — never fit on the test set
X_test_scaled = scaler.transform(X_test)

print("7. Generating predictions (threshold: 0.50)...")
chosen_threshold = 0.50
test_probabilities = best_model.predict_proba(X_test_scaled)[:, 1]

# Label according to the 0.50 threshold
final_predictions = (test_probabilities >= chosen_threshold).astype(int)

# =============================================================================
# 4. SAVE THE SUBMISSION FILE
# =============================================================================
print("8. Writing submission file (submission.xlsx)...")
os.makedirs('models-output', exist_ok=True)

submission_df = pd.DataFrame({
    'user_id': test_user_ids,
    'churn': final_predictions
})

submission_path = 'models-output/submission.xlsx'
submission_df.to_excel(submission_path, index=False)

print("\n" + "=" * 80)
print(f"Submission file created successfully: {submission_path}")
print(f"Total users predicted: {len(submission_df)}")
print(f"Predicted churn (1) count: {submission_df['churn'].sum()}")
print(f"Predicted keep (0) count: {len(submission_df) - submission_df['churn'].sum()}")
print("=" * 80)


# =============================================================================
# 5. FEATURE IMPORTANCE ANALYSIS
# =============================================================================
print("\n" + "=" * 80)
print("             TOP FEATURES (FEATURE IMPORTANCE)")
print("=" * 80)

# Importances from the champion model, names from the training columns
importance_df = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': best_model.feature_importances_
})

# Sort by importance, descending
importance_df = importance_df.sort_values(by='Importance', ascending=False).reset_index(drop=True)

# Print the top 20 features
print(importance_df.head(20).to_string(index=False))

# Save as Excel for reporting
importance_path = 'models-output/Feature_Importances.xlsx'
importance_df.to_excel(importance_path, index=False)
print(f"\nFeature importance table saved: {importance_path}")
print("=" * 80)
