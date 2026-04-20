# ============================================================
# REGRESSION MODELS IN PYTHON
# 1. Simple Linear Regression
# 2. Logistic Regression
# 3. Multiple Linear Regression
# Using built-in datasets with beginner-friendly explanations
# ============================================================

# pip install scikit-learn matplotlib pandas numpy seaborn statsmodels

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (mean_squared_error, r2_score,
                             accuracy_score, confusion_matrix,
                             classification_report)
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("  REGRESSION MODELS IN PYTHON")
print("=" * 60)


# ============================================================
# PART 1: SIMPLE LINEAR REGRESSION
# Goal: Predict ONE output using ONE input
# Dataset: We'll use a simple relationship from sklearn
# ============================================================
print("\n" + "=" * 60)
print("PART 1: SIMPLE LINEAR REGRESSION")
print("=" * 60)
print("Goal: Predict Car MPG from its Weight\n")

# --- Create dataset from mtcars-like data ---
np.random.seed(42)
n = 50
# Heavier cars usually have lower mpg (negative relationship)
weight = np.random.uniform(1.5, 5.5, n)
mpg = 40 - 5 * weight + np.random.normal(0, 2, n)
df_slr = pd.DataFrame({'weight': weight, 'mpg': mpg})

# --- Split data into Train and Test ---
X = df_slr[['weight']]  # Input: weight (2D array needed)
y = df_slr['mpg']        # Output: mpg

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

# --- Train the model ---
slr_model = LinearRegression()
slr_model.fit(X_train, y_train)

# --- Model coefficients ---
print(f"\nModel Formula: MPG = {slr_model.intercept_:.2f} + ({slr_model.coef_[0]:.2f}) × Weight")
print("Interpretation: For every 1-unit increase in weight, MPG decreases by",
      abs(round(slr_model.coef_[0], 2)))

# --- Predictions ---
y_pred = slr_model.predict(X_test)

# --- Evaluate the model ---
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
print(f"\nModel Performance:")
print(f"  R² Score   : {r2:.4f}  → Model explains {r2*100:.1f}% of variance in MPG")
print(f"  RMSE       : {rmse:.4f}  → Average prediction error ≈ {rmse:.1f} mpg")

# --- Visualize ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Simple Linear Regression - Weight vs MPG", fontsize=14)

# Scatter + Regression Line
axes[0].scatter(X_test, y_test, color='blue', alpha=0.6, label='Actual')
axes[0].plot(X_test.sort_values('weight'),
             slr_model.predict(X_test.sort_values('weight')),
             color='red', linewidth=2, label='Predicted Line')
axes[0].set_xlabel("Car Weight")
axes[0].set_ylabel("Miles Per Gallon")
axes[0].set_title("Regression Line")
axes[0].legend()

# Residual Plot
residuals = y_test - y_pred
axes[1].scatter(y_pred, residuals, color='green', alpha=0.6)
axes[1].axhline(y=0, color='red', linestyle='--')
axes[1].set_xlabel("Predicted MPG")
axes[1].set_ylabel("Residuals (Actual - Predicted)")
axes[1].set_title("Residual Plot (should be random around 0)")

plt.tight_layout()
plt.savefig('simple_linear_regression.png', dpi=100)
plt.show()
print("✅ Simple Linear Regression Complete!")


# ============================================================
# PART 2: LOGISTIC REGRESSION
# Goal: Predict a CATEGORY (Yes/No) from inputs
# Dataset: Breast Cancer dataset (Malignant or Benign)
# ============================================================
print("\n" + "=" * 60)
print("PART 2: LOGISTIC REGRESSION")
print("=" * 60)
print("Goal: Predict if a tumor is Malignant (1) or Benign (0)\n")

# --- Load Breast Cancer Dataset ---
cancer = datasets.load_breast_cancer()
X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
y = cancer.target  # 0 = Malignant, 1 = Benign

print(f"Dataset shape: {X.shape}")
print(f"Malignant (0): {sum(y == 0)}, Benign (1): {sum(y == 1)}")

# --- Use only 2 features for simplicity ---
X_simple = X[['mean radius', 'mean texture']]

# --- Split data ---
X_train, X_test, y_train, y_test = train_test_split(
    X_simple, y, test_size=0.25, random_state=42)

# --- Scale the features (important for Logistic Regression) ---
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# --- Train Logistic Regression ---
log_model = LogisticRegression(random_state=42)
log_model.fit(X_train_sc, y_train)

# --- Predictions ---
y_pred = log_model.predict(X_test_sc)
y_prob = log_model.predict_proba(X_test_sc)[:, 1]  # Probability of being Benign

# --- Evaluate ---
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.4f} → Correctly classified {accuracy*100:.1f}% of tumors")
print("\nConfusion Matrix:")
print("              Predicted Malignant  Predicted Benign")
print(f"Actual Malignant   {cm[0][0]:>8}             {cm[0][1]:>8}")
print(f"Actual Benign      {cm[1][0]:>8}             {cm[1][1]:>8}")

print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Malignant', 'Benign']))

# --- Visualize ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Logistic Regression - Tumor Classification", fontsize=14)

# Decision Boundary
x1_range = np.linspace(X_train_sc[:, 0].min() - 0.5, X_train_sc[:, 0].max() + 0.5, 200)
x2_range = np.linspace(X_train_sc[:, 1].min() - 0.5, X_train_sc[:, 1].max() + 0.5, 200)
xx1, xx2 = np.meshgrid(x1_range, x2_range)
Z = log_model.predict(np.c_[xx1.ravel(), xx2.ravel()]).reshape(xx1.shape)

axes[0].contourf(xx1, xx2, Z, alpha=0.3, cmap='RdYlGn')
scatter = axes[0].scatter(X_test_sc[:, 0], X_test_sc[:, 1],
                          c=y_test, cmap='RdYlGn', edgecolors='black', s=40)
axes[0].set_xlabel("Mean Radius (scaled)")
axes[0].set_ylabel("Mean Texture (scaled)")
axes[0].set_title("Decision Boundary\n(Green=Benign, Red=Malignant)")

# Confusion Matrix Heatmap
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Malignant', 'Benign'],
            yticklabels=['Malignant', 'Benign'], ax=axes[1])
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")
axes[1].set_title("Confusion Matrix")

plt.tight_layout()
plt.savefig('logistic_regression.png', dpi=100)
plt.show()
print("✅ Logistic Regression Complete!")


# ============================================================
# PART 3: MULTIPLE LINEAR REGRESSION
# Goal: Predict ONE output using MULTIPLE inputs
# Dataset: Boston Housing (predict house price)
# ============================================================
print("\n" + "=" * 60)
print("PART 3: MULTIPLE LINEAR REGRESSION")
print("=" * 60)
print("Goal: Predict House Price using Multiple Features\n")

# --- Load Boston-like dataset ---
# Using California Housing as Boston is deprecated
from sklearn.datasets import fetch_california_housing
housing = fetch_california_housing()
X = pd.DataFrame(housing.data, columns=housing.feature_names)
y = pd.Series(housing.target, name='Price')

print(f"Dataset shape: {X.shape}")
print("Features used:")
for i, col in enumerate(X.columns):
    print(f"  {i+1}. {col}")

# --- Select 4 features for clarity ---
features = ['MedInc', 'HouseAge', 'AveRooms', 'AveOccup']
X_sel = X[features]

print(f"\nUsing {len(features)} features: {features}")

# --- Split data ---
X_train, X_test, y_train, y_test = train_test_split(
    X_sel, y, test_size=0.2, random_state=42)

# --- Train model ---
mlr_model = LinearRegression()
mlr_model.fit(X_train, y_train)

# --- Coefficients ---
print("\nModel Coefficients (how much each feature affects price):")
coef_df = pd.DataFrame({
    'Feature': features,
    'Coefficient': mlr_model.coef_,
    'Interpretation': ['↑' if c > 0 else '↓' for c in mlr_model.coef_]
})
print(coef_df.to_string(index=False))
print(f"Intercept: {mlr_model.intercept_:.4f}")

# --- Predictions ---
y_pred = mlr_model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nModel Performance:")
print(f"  R² Score : {r2:.4f}  → Model explains {r2*100:.1f}% of price variation")
print(f"  RMSE     : {np.sqrt(mse):.4f}")

# --- Statsmodels for detailed statistics ---
print("\n--- Detailed Stats (statsmodels) ---")
X_train_sm = sm.add_constant(X_train)
sm_model = sm.OLS(y_train, X_train_sm).fit()
print(sm_model.summary().tables[1])  # Just the coefficient table

# --- Visualize ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Multiple Linear Regression - Housing Price", fontsize=14)

# Actual vs Predicted
axes[0].scatter(y_test, y_pred, alpha=0.3, color='steelblue')
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
             'r--', linewidth=2, label='Perfect prediction')
axes[0].set_xlabel("Actual Price")
axes[0].set_ylabel("Predicted Price")
axes[0].set_title("Actual vs Predicted")
axes[0].legend()

# Residuals
residuals = y_test - y_pred
axes[1].scatter(y_pred, residuals, alpha=0.3, color='green')
axes[1].axhline(y=0, color='red', linestyle='--')
axes[1].set_xlabel("Predicted Price")
axes[1].set_ylabel("Residuals")
axes[1].set_title("Residual Plot")

# Feature Importance (coefficients)
colors = ['green' if c > 0 else 'red' for c in mlr_model.coef_]
axes[2].barh(features, mlr_model.coef_, color=colors)
axes[2].axvline(x=0, color='black', linestyle='-')
axes[2].set_title("Feature Coefficients\n(Green=Positive, Red=Negative)")
axes[2].set_xlabel("Coefficient Value")

plt.tight_layout()
plt.savefig('multiple_linear_regression.png', dpi=100)
plt.show()
print("✅ Multiple Linear Regression Complete!")

print("\n" + "=" * 60)
print("ALL REGRESSION MODELS COMPLETE!")
print("Saved plots: simple_linear_regression.png,")
print("             logistic_regression.png,")
print("             multiple_linear_regression.png")
print("=" * 60)
