# ============================================================
# DATA ANALYTICS LIBRARY IN PYTHON
# Using 5 Libraries, 5 Functions Each
# All examples use built-in / famous datasets
# ============================================================

# Install required libraries:
# pip install numpy pandas scipy statsmodels scikit-learn

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from sklearn import datasets

print("=" * 60)
print("  DATA ANALYTICS LIBRARY IN PYTHON")
print("=" * 60)


# ============================================================
# 1. NumPy - Numerical Computing Library
# ============================================================
print("\n--- 1. NumPy (Numerical Computing) ---")

# Load a simple array (like a dataset column)
data = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])

# Function 1: np.mean() - Calculate average
mean_val = np.mean(data)
print(f"1. Mean of data: {mean_val}")

# Function 2: np.std() - Calculate standard deviation
std_val = np.std(data)
print(f"2. Standard Deviation: {std_val:.2f}")

# Function 3: np.median() - Find the middle value
median_val = np.median(data)
print(f"3. Median: {median_val}")

# Function 4: np.percentile() - Find percentiles
p25 = np.percentile(data, 25)
p75 = np.percentile(data, 75)
print(f"4. 25th Percentile: {p25}, 75th Percentile: {p75}")

# Function 5: np.corrcoef() - Correlation between two arrays
x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 5, 4, 5])
corr = np.corrcoef(x, y)[0, 1]
print(f"5. Correlation between x and y: {corr:.4f}")


# ============================================================
# 2. Pandas - Data Manipulation Library
# ============================================================
print("\n--- 2. Pandas (Data Manipulation) ---")

# Load built-in Titanic-like dataset using seaborn
# We'll create a simple DataFrame for demonstration
df = pd.DataFrame({
    'Name':   ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'],
    'Age':    [25, 30, 35, 28, 22],
    'Salary': [50000, 60000, 70000, 55000, 45000],
    'Dept':   ['HR', 'IT', 'IT', 'HR', 'Finance']
})

# Function 1: df.describe() - Summary statistics
print("1. describe() - Summary Statistics:")
print(df[['Age', 'Salary']].describe())

# Function 2: df.groupby() - Group data and aggregate
print("\n2. groupby() - Average Salary by Department:")
print(df.groupby('Dept')['Salary'].mean())

# Function 3: df.sort_values() - Sort rows
print("\n3. sort_values() - Sorted by Age:")
print(df.sort_values('Age')[['Name', 'Age']])

# Function 4: df.isnull().sum() - Count missing values
print("\n4. isnull().sum() - Missing Values:")
print(df.isnull().sum())

# Function 5: df.corr() - Correlation matrix
print("\n5. corr() - Correlation Matrix:")
print(df[['Age', 'Salary']].corr())


# ============================================================
# 3. SciPy - Scientific Computing Library
# ============================================================
print("\n--- 3. SciPy (Scientific Computing) ---")

# Sample data (scores of two groups)
group1 = [85, 90, 78, 92, 88, 76, 95, 80]
group2 = [70, 75, 68, 80, 72, 65, 78, 74]

# Function 1: stats.ttest_ind() - Independent t-test
t_stat, p_value = stats.ttest_ind(group1, group2)
print(f"1. T-test: t={t_stat:.3f}, p={p_value:.4f}")

# Function 2: stats.norm() - Normal distribution
# Find probability that a value is less than 1.96 (standard normal)
prob = stats.norm.cdf(1.96)
print(f"2. P(Z < 1.96) = {prob:.4f}")

# Function 3: stats.pearsonr() - Pearson correlation with p-value
x = [1, 2, 3, 4, 5, 6, 7]
y = [2, 3, 5, 4, 6, 7, 8]
r, p = stats.pearsonr(x, y)
print(f"3. Pearson r={r:.4f}, p={p:.4f}")

# Function 4: stats.chi2_contingency() - Chi-square test
# Example: Are gender and preference independent?
table = [[30, 20], [10, 40]]  # contingency table
chi2, p, dof, expected = stats.chi2_contingency(table)
print(f"4. Chi-square={chi2:.3f}, p={p:.4f}")

# Function 5: stats.describe() - Full statistical description
desc = stats.describe(group1)
print(f"5. SciPy describe: min={desc.minmax[0]}, max={desc.minmax[1]}, mean={desc.mean:.2f}")


# ============================================================
# 4. Statsmodels - Statistical Modeling
# ============================================================
print("\n--- 4. Statsmodels (Statistical Modeling) ---")

# Using built-in Longley dataset (economic data)
longley = sm.datasets.longley.load_pandas().data
print("Dataset: Longley Economic Data (first 3 rows)")
print(longley.head(3))

# Function 1: OLS - Ordinary Least Squares Regression
X = sm.add_constant(longley['YEAR'])   # add intercept
y = longley['TOTEMP']                  # total employment
model = sm.OLS(y, X).fit()
print(f"\n1. OLS R-squared: {model.rsquared:.4f}")

# Function 2: model.summary() - Full model summary (showing key parts)
print(f"2. OLS Coefficients:\n{model.params}")

# Function 3: Durbin-Watson test for autocorrelation
from statsmodels.stats.stattools import durbin_watson
dw = durbin_watson(model.resid)
print(f"3. Durbin-Watson statistic: {dw:.4f} (2=no autocorrelation)")

# Function 4: ACF - Autocorrelation Function (for time series)
from statsmodels.tsa.stattools import acf
acf_vals = acf(longley['TOTEMP'], nlags=5)
print(f"4. ACF values (lags 0-5): {np.round(acf_vals, 3)}")

# Function 5: ADF Test - Check if time series is stationary
from statsmodels.tsa.stattools import adfuller
adf_result = adfuller(longley['TOTEMP'])
print(f"5. ADF Test p-value: {adf_result[1]:.4f} ({'Stationary' if adf_result[1] < 0.05 else 'Non-stationary'})")


# ============================================================
# 5. Scikit-learn - Machine Learning Library (Analytics Part)
# ============================================================
print("\n--- 5. Scikit-learn (Data Analytics Tools) ---")

# Load famous Iris dataset
iris = datasets.load_iris()
X = iris.data
y = iris.target

# Function 1: train_test_split - Split data
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print(f"1. Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# Function 2: StandardScaler - Normalize data
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"2. Scaled mean (should be ~0): {X_scaled.mean():.6f}")

# Function 3: PCA - Principal Component Analysis
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print(f"3. PCA explained variance: {pca.explained_variance_ratio_.round(3)}")

# Function 4: cross_val_score - Cross validation
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=3)
scores = cross_val_score(knn, X, y, cv=5)
print(f"4. Cross-val accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")

# Function 5: confusion_matrix - Evaluate predictions
from sklearn.metrics import confusion_matrix
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
print(f"5. Confusion Matrix:\n{cm}")

print("\n✅ Data Analytics Python - COMPLETE!")
