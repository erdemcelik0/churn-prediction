import os
import time
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (roc_auc_score, f1_score, accuracy_score,
                             precision_score, recall_score, confusion_matrix, roc_curve)

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

print("Loading data...")
df = pd.read_excel('fe_train.xlsx')
y = df['churn']
X = df.drop(columns=['churn'])
print(f"Class distribution:\n{y.value_counts(normalize=True).round(3)}")

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled   = scaler.transform(X_val)

model_configs = [
    ("Logistic Regression",
     LogisticRegression(C=0.1,  solver='lbfgs',
                        max_iter=300, class_weight='balanced', random_state=42)),
    ("Logistic Regression (C=1)",
     LogisticRegression(C=1.0,  solver='lbfgs',
                        max_iter=300, class_weight='balanced', random_state=42)),
    ("Random Forest",
     RandomForestClassifier(n_estimators=50, max_depth=10,
                             class_weight='balanced', n_jobs=-1, random_state=42)),
    ("Random Forest (deep)",
     RandomForestClassifier(n_estimators=50, max_depth=None,
                             class_weight='balanced', n_jobs=-1, random_state=42)),
    ("Gradient Boosting",
     GradientBoostingClassifier(n_estimators=50, max_depth=4,
                                 learning_rate=0.1, random_state=42)),
    ("Neural Network",
     MLPClassifier(hidden_layer_sizes=(64,), alpha=0.01,
                   max_iter=100, early_stopping=True,
                   n_iter_no_change=5, random_state=42)),
    ("KNN",
     KNeighborsClassifier(n_neighbors=11, weights='distance',
                          algorithm='ball_tree', n_jobs=-1)),
]

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

optimal_results = []
roc_data        = {}
cm_texts        = []

print("\n--- TRAINING MODELS ---\n")

for model_name, model in model_configs:
    start_time = time.time()

    cv_auc = cross_val_score(model, X_train_scaled, y_train,
                              cv=cv, scoring='roc_auc', n_jobs=-1).mean()

    model.fit(X_train_scaled, y_train)
    y_prob = model.predict_proba(X_val_scaled)[:, 1]

    # Threshold optimization: pick the cutoff that maximizes validation F1
    best_thr, best_f1 = 0.5, 0.0
    for thr in np.arange(0.20, 0.80, 0.02):   # 0.02 step instead of 0.01 to keep it fast
        y_tmp = (y_prob >= thr).astype(int)
        score = f1_score(y_val, y_tmp, zero_division=0)
        if score > best_f1:
            best_f1, best_thr = score, thr

    y_pred = (y_prob >= best_thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()

    cm_str  = f"--- {model_name} (threshold={best_thr:.2f}) ---\n"
    cm_str += f"                     | Pred: Stay (0)    | Pred: Churn (1)     |\n"
    cm_str += f"Actual: Stay (0)     | TN: {tn:<13} | FP: {fp:<15} |\n"
    cm_str += f"Actual: Churn (1)    | FN: {fn:<13} | TP: {tp:<15} |\n"
    cm_texts.append(cm_str)

    val_auc     = roc_auc_score(y_val, y_prob)
    npv         = tn / (tn + fn) if (tn + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    fpr, tpr, _ = roc_curve(y_val, y_prob)
    roc_data[model_name] = (fpr, tpr, val_auc)

    elapsed = (time.time() - start_time) / 60
    print(f"[{model_name}] {elapsed:.1f} dk | CV AUC: {cv_auc:.4f} | Val AUC: {val_auc:.4f} | Thr: {best_thr:.2f}")

    optimal_results.append({
        "Model":     model_name,
        "Threshold": round(best_thr, 2),
        "AUC":       round(val_auc, 4),
        "F1":        round(best_f1, 4),
        "Acc":       round(accuracy_score(y_val, y_pred), 4),
        "Prec":      round(precision_score(y_val, y_pred, zero_division=0), 4),
        "NPV":       round(npv, 4),
        "Sens":      round(recall_score(y_val, y_pred), 4),
        "Spec":      round(specificity, 4)
    })

results_df = (pd.DataFrame(optimal_results)
              .sort_values(by='AUC', ascending=False)
              .reset_index(drop=True))

print("\n" + "=" * 110)
print("                            RESULTS")
print("=" * 110)
print(results_df.to_string(index=False))
print("=" * 110)

print("\n=== CONFUSION MATRICES ===\n")
for cm in cm_texts:
    print(cm)

os.makedirs('models-output', exist_ok=True)
results_df.to_excel('models-output/optimization_results.xlsx', index=False)
with open('models-output/optimization_results.txt', 'w', encoding='utf-8') as f:
    f.write("=== RESULTS ===\n\n")
    f.write(results_df.to_string(index=False))
    f.write("\n\n\n=== CONFUSION MATRICES ===\n\n")
    for cm in cm_texts:
        f.write(cm + "\n")

plt.figure(figsize=(10, 8))
for model_name, (fpr, tpr, auc_val) in roc_data.items():
    plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {auc_val:.3f})')
plt.plot([0, 1], [0, 1], color='black', lw=2, linestyle='--', label='Random Chance')
plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve Comparison', fontsize=14)
plt.legend(loc="lower right", fontsize=9)
plt.grid(alpha=0.4)
plt.tight_layout()
plt.savefig('models-output/ROC.png', dpi=300)
plt.show()