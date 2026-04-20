# ============================================================
# DAV - DATA ANALYSIS AND VISUALIZATION USING PYTHON
# Specific Dataset: Titanic (via seaborn built-in)
# Full end-to-end exploratory data analysis
# ============================================================

# pip install seaborn matplotlib pandas numpy scipy

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("  DAV: DATA ANALYSIS & VISUALIZATION IN PYTHON")
print("  Dataset: Titanic Passenger Dataset")
print("=" * 60)


# ============================================================
# PART 1: LOAD AND UNDERSTAND THE DATA
# ============================================================
print("\n--- PART 1: Load & Understand the Dataset ---")

# Load Titanic dataset (built into seaborn)
df = sns.load_dataset('titanic')

print(f"\nDataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print("\nColumn Names and Data Types:")
print(df.dtypes)

print("\nFirst 5 rows:")
print(df[['survived', 'pclass', 'sex', 'age', 'fare', 'embarked', 'class']].head())

print("\nDataset Summary:")
print(df.describe())

print("\nMissing Values:")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
print(missing_df[missing_df['Missing Count'] > 0])


# ============================================================
# PART 2: UNIVARIATE ANALYSIS (One variable at a time)
# ============================================================
print("\n--- PART 2: Univariate Analysis ---")

# Survival rate
survival_rate = df['survived'].mean() * 100
print(f"\nOverall Survival Rate: {survival_rate:.1f}%")
print(f"Survived: {df['survived'].sum()}, Died: {(df['survived'] == 0).sum()}")

# Age statistics
age_clean = df['age'].dropna()
print(f"\nAge Statistics:")
print(f"  Mean   : {age_clean.mean():.1f} years")
print(f"  Median : {age_clean.median():.1f} years")
print(f"  Std Dev: {age_clean.std():.1f} years")
print(f"  Min    : {age_clean.min():.0f} years")
print(f"  Max    : {age_clean.max():.0f} years")

# Class distribution
print(f"\nPassenger Class Distribution:")
class_counts = df['class'].value_counts()
for cls, count in class_counts.items():
    pct = count / len(df) * 100
    print(f"  {cls}: {count} passengers ({pct:.1f}%)")


# ============================================================
# PART 3: BIVARIATE ANALYSIS (Two variables at a time)
# ============================================================
print("\n--- PART 3: Bivariate Analysis ---")

# Survival by gender
print("\nSurvival Rate by Gender:")
gender_survival = df.groupby('sex')['survived'].mean() * 100
for gender, rate in gender_survival.items():
    print(f"  {gender.capitalize()}: {rate:.1f}%")

# Survival by class
print("\nSurvival Rate by Passenger Class:")
class_survival = df.groupby('class')['survived'].mean() * 100
for cls, rate in class_survival.items():
    print(f"  {cls}: {rate:.1f}%")

# Age vs Survival
survivors_age = df[df['survived'] == 1]['age'].dropna()
non_survivors_age = df[df['survived'] == 0]['age'].dropna()
print(f"\nAge - Survivors    : mean={survivors_age.mean():.1f}, median={survivors_age.median():.1f}")
print(f"Age - Non-Survivors: mean={non_survivors_age.mean():.1f}, median={non_survivors_age.median():.1f}")

# Statistical test: t-test for age difference
t_stat, p_value = stats.ttest_ind(survivors_age, non_survivors_age)
print(f"\nT-test (Survivors vs Non-survivors age): t={t_stat:.3f}, p={p_value:.4f}")
if p_value < 0.05:
    print("  → Age difference IS statistically significant (p < 0.05)")
else:
    print("  → Age difference is NOT statistically significant")

# Fare statistics by class
print("\nAverage Fare by Class:")
fare_by_class = df.groupby('class')['fare'].mean()
for cls, fare in fare_by_class.items():
    print(f"  {cls}: ${fare:.2f}")


# ============================================================
# PART 4: FULL VISUALIZATION DASHBOARD
# ============================================================
print("\n--- PART 4: Creating Visualization Dashboard ---")

fig = plt.figure(figsize=(18, 14))
fig.suptitle("Titanic Dataset - Complete EDA Dashboard",
             fontsize=18, fontweight='bold', y=0.98)

# --- Row 1: Basic distributions ---
# Plot 1.1: Survival count
ax1 = fig.add_subplot(3, 4, 1)
survival_labels = ['Died (0)', 'Survived (1)']
survival_counts = df['survived'].value_counts().sort_index()
bars = ax1.bar(survival_labels, survival_counts, color=['#E74C3C', '#2ECC71'], edgecolor='black')
ax1.set_title("Survival Count", fontweight='bold')
ax1.set_ylabel("Count")
for bar, count in zip(bars, survival_counts):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
             str(count), ha='center', va='bottom', fontweight='bold')

# Plot 1.2: Passenger class distribution
ax2 = fig.add_subplot(3, 4, 2)
class_counts = df['class'].value_counts()
ax2.pie(class_counts, labels=class_counts.index, autopct='%1.1f%%',
        colors=['#3498DB', '#F39C12', '#8E44AD'], startangle=90)
ax2.set_title("Passenger Class Distribution", fontweight='bold')

# Plot 1.3: Gender distribution
ax3 = fig.add_subplot(3, 4, 3)
gender_counts = df['sex'].value_counts()
ax3.bar(gender_counts.index, gender_counts.values,
        color=['#3498DB', '#E91E63'], edgecolor='black')
ax3.set_title("Gender Distribution", fontweight='bold')
ax3.set_ylabel("Count")

# Plot 1.4: Age distribution
ax4 = fig.add_subplot(3, 4, 4)
ax4.hist(df['age'].dropna(), bins=30, color='steelblue', edgecolor='white', alpha=0.8)
ax4.axvline(df['age'].median(), color='red', linestyle='--', label=f'Median: {df["age"].median():.0f}')
ax4.set_title("Age Distribution", fontweight='bold')
ax4.set_xlabel("Age")
ax4.set_ylabel("Frequency")
ax4.legend()

# --- Row 2: Survival analysis ---
# Plot 2.1: Survival by gender
ax5 = fig.add_subplot(3, 4, 5)
gender_surv = df.groupby(['sex', 'survived']).size().unstack()
gender_surv.plot(kind='bar', ax=ax5, color=['#E74C3C', '#2ECC71'],
                 edgecolor='black', rot=0)
ax5.set_title("Survival by Gender", fontweight='bold')
ax5.set_xlabel("Gender")
ax5.set_ylabel("Count")
ax5.legend(['Died', 'Survived'])

# Plot 2.2: Survival by class
ax6 = fig.add_subplot(3, 4, 6)
class_surv = df.groupby(['class', 'survived']).size().unstack()
class_surv.plot(kind='bar', ax=ax6, color=['#E74C3C', '#2ECC71'],
                edgecolor='black', rot=0)
ax6.set_title("Survival by Class", fontweight='bold')
ax6.set_xlabel("Class")
ax6.set_ylabel("Count")
ax6.legend(['Died', 'Survived'])

# Plot 2.3: Age boxplot by survival
ax7 = fig.add_subplot(3, 4, 7)
surv_0 = df[df['survived'] == 0]['age'].dropna()
surv_1 = df[df['survived'] == 1]['age'].dropna()
bp = ax7.boxplot([surv_0, surv_1], labels=['Died', 'Survived'],
                  patch_artist=True)
bp['boxes'][0].set_facecolor('#E74C3C')
bp['boxes'][1].set_facecolor('#2ECC71')
ax7.set_title("Age Distribution by Survival", fontweight='bold')
ax7.set_ylabel("Age")

# Plot 2.4: Fare boxplot by class
ax8 = fig.add_subplot(3, 4, 8)
fare_data = [df[df['class'] == cls]['fare'].dropna() for cls in ['First', 'Second', 'Third']]
bp2 = ax8.boxplot(fare_data, labels=['First', 'Second', 'Third'],
                   patch_artist=True)
colors_box = ['#F1C40F', '#95A5A6', '#CD6155']
for box, color in zip(bp2['boxes'], colors_box):
    box.set_facecolor(color)
ax8.set_title("Fare by Passenger Class", fontweight='bold')
ax8.set_ylabel("Fare ($)")

# --- Row 3: Advanced analysis ---
# Plot 3.1: Survival rate by class and gender (heatmap)
ax9 = fig.add_subplot(3, 4, 9)
pivot = df.pivot_table(values='survived', index='class',
                        columns='sex', aggfunc='mean') * 100
sns.heatmap(pivot, annot=True, fmt='.1f', cmap='RdYlGn',
            ax=ax9, vmin=0, vmax=100, cbar_kws={'label': 'Survival %'})
ax9.set_title("Survival Rate % (Class × Gender)", fontweight='bold')

# Plot 3.2: Age vs Fare scatter
ax10 = fig.add_subplot(3, 4, 10)
scatter_data = df.dropna(subset=['age', 'fare'])
ax10.scatter(scatter_data['age'], scatter_data['fare'],
             c=scatter_data['survived'], cmap='RdYlGn',
             alpha=0.5, s=20)
ax10.set_title("Age vs Fare (Color=Survival)", fontweight='bold')
ax10.set_xlabel("Age")
ax10.set_ylabel("Fare ($)")
ax10.set_ylim(0, 300)

# Plot 3.3: Embarkation port analysis
ax11 = fig.add_subplot(3, 4, 11)
embark_surv = df.groupby('embark_town')['survived'].mean() * 100
embark_surv = embark_surv.dropna().sort_values()
ax11.barh(embark_surv.index, embark_surv.values,
          color=['#3498DB', '#E74C3C', '#2ECC71'])
ax11.set_title("Survival Rate by Port", fontweight='bold')
ax11.set_xlabel("Survival Rate (%)")
for i, (val, name) in enumerate(zip(embark_surv.values, embark_surv.index)):
    ax11.text(val + 0.5, i, f'{val:.1f}%', va='center')

# Plot 3.4: Correlation heatmap
ax12 = fig.add_subplot(3, 4, 12)
numeric_cols = df[['survived', 'pclass', 'age', 'fare', 'sibsp', 'parch']].copy()
corr = numeric_cols.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            ax=ax12, mask=mask, vmin=-1, vmax=1)
ax12.set_title("Correlation Matrix", fontweight='bold')

plt.tight_layout()
plt.savefig('dav_python_titanic.png', dpi=100, bbox_inches='tight')
plt.show()

print("✅ Visualization Dashboard created!")


# ============================================================
# PART 5: KEY INSIGHTS SUMMARY
# ============================================================
print("\n--- PART 5: Key Insights Summary ---")
print("=" * 50)

insights = [
    f"1. Overall survival rate was {survival_rate:.1f}%",
    f"2. Women had a much higher survival rate ({df[df['sex']=='female']['survived'].mean()*100:.1f}%) than men ({df[df['sex']=='male']['survived'].mean()*100:.1f}%)",
    f"3. First class had the highest survival rate ({df[df['class']=='First']['survived'].mean()*100:.1f}%)",
    f"4. Third class had the lowest survival rate ({df[df['class']=='Third']['survived'].mean()*100:.1f}%)",
    f"5. Average fare for First class: ${df[df['class']=='First']['fare'].mean():.2f} vs Third: ${df[df['class']=='Third']['fare'].mean():.2f}",
    f"6. {df['age'].isnull().sum()} passengers had missing age data ({df['age'].isnull().mean()*100:.1f}%)",
]

for insight in insights:
    print(f"  ✅ {insight}")

print("\n✅ DAV Python - COMPLETE!")
print("   Saved: dav_python_titanic.png")
