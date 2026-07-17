import pandas as pd
import matplotlib.pyplot as plt
import os

# 1. CREATE GRAPHS DIRECTORY
# Check if 'graphs' folder exists, if not, create it automatically
os.makedirs('graphs', exist_ok=True)

# 2. LOAD THE DATA
# Make sure the file name matches your saved Excel file
df = pd.read_excel('cleaned_train.xlsx')

# 3. CREATE REQUESTED COMBINED FEATURES
df['total_hints'] = df['hint1_cnt'] + df['hint2_cnt'] + df['hint3_cnt']
df['total_forced_ads'] = df['banner_impr'] + df['inter_impr']

# 4. CHURN RATES FOR CATEGORICAL VARIABLES (BAR PLOT)
cat_cols = ['device_brand', 'lang', 'campaignid', 'partnerid']

for col in cat_cols:
    plt.figure(figsize=(10, 5))

    # Get the top 10 most frequent values for the category
    top_10_cats = df[col].value_counts().nlargest(10).index

    # Filter the dataframe for only these top 10 categories
    temp_df = df[df[col].isin(top_10_cats)]

    # Calculate the average churn rate (%)
    churn_rates = temp_df.groupby(col)['churn'].mean().sort_values(ascending=False) * 100

    # Plotting
    churn_rates.plot(kind='bar', color='#3498db', edgecolor='black')
    plt.title(f"Churn Rate (%) by Top 10 '{col.upper()}' Values", fontsize=14)
    plt.ylabel('Churn Rate (%)', fontsize=12)
    plt.xlabel(col.upper(), fontsize=12)
    plt.xticks(rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()

    # Save the figure into the 'graphs' folder
    plt.savefig(f'graphs/categorical_{col}_churn.png', dpi=300)
    plt.close()  # Close the plot to free memory

# 5. CHURN COMPARISON FOR NUMERICAL VARIABLES (BOXPLOT)
num_cols = [
    'ecpi', 'current_gold', 'totalPowerUp', 'bonus_cnt',
    'duration', 'total_hints', 'lvl_no', 'repeat_cnt',
    'total_forced_ads', 'rewarded_impr'
]

for col in num_cols:
    fig, ax = plt.subplots(figsize=(8, 5))

    # Hide outliers using showfliers=False to make the boxes readable
    df.boxplot(column=col, by='churn', ax=ax, grid=False, showfliers=False,
               boxprops=dict(linewidth=2, color='#2c3e50'),
               medianprops=dict(linewidth=2, color='#e74c3c'),
               whiskerprops=dict(linewidth=2, color='#2c3e50'),
               capprops=dict(linewidth=2, color='#2c3e50'))

    plt.title(f"Distribution of '{col.upper()}' by Churn Status", fontsize=14)
    plt.suptitle('')  # Removes the default pandas boxplot title
    plt.xlabel('Churn (0: Stayed, 1: Churned)', fontsize=12)
    plt.ylabel(col.upper(), fontsize=12)

    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()

    # Save the figure into the 'graphs' folder
    plt.savefig(f'graphs/numerical_{col}_churn.png', dpi=300)
    plt.close()