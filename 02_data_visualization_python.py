# ============================================================
# DATA VISUALIZATION LIBRARY IN PYTHON
# Using 5 Libraries, 5 Functions Each
# All examples use built-in / famous datasets
# ============================================================

# Install required libraries:
# pip install matplotlib seaborn plotly bokeh altair pandas scikit-learn

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import pandas as pd
import numpy as np
from sklearn import datasets

print("=" * 60)
print("  DATA VISUALIZATION LIBRARY IN PYTHON")
print("=" * 60)
print("Note: Plots will open in windows / browser tabs")


# Load datasets
iris = datasets.load_iris()
iris_df = pd.DataFrame(iris.data, columns=iris.feature_names)
iris_df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

tips = sns.load_dataset('tips')      # Restaurant tips dataset
flights = sns.load_dataset('flights') # Flight passengers dataset


# ============================================================
# 1. Matplotlib - Base Plotting Library
# ============================================================
print("\n--- 1. Matplotlib (Base Plotting) ---")

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Matplotlib - 5 Plot Types", fontsize=16, fontweight='bold')

# Function 1: plt.plot() - Line chart
x = range(1, 11)
y = [i**2 for i in x]
axes[0, 0].plot(x, y, color='blue', marker='o', linewidth=2)
axes[0, 0].set_title("1. Line Chart (plt.plot)")
axes[0, 0].set_xlabel("X values")
axes[0, 0].set_ylabel("X squared")

# Function 2: plt.bar() - Bar chart
categories = ['A', 'B', 'C', 'D', 'E']
values = [23, 45, 12, 67, 34]
axes[0, 1].bar(categories, values, color='green', edgecolor='black')
axes[0, 1].set_title("2. Bar Chart (plt.bar)")
axes[0, 1].set_xlabel("Categories")
axes[0, 1].set_ylabel("Values")

# Function 3: plt.scatter() - Scatter plot
axes[0, 2].scatter(iris_df['sepal length (cm)'],
                   iris_df['petal length (cm)'],
                   c=iris.target, cmap='viridis', alpha=0.7)
axes[0, 2].set_title("3. Scatter Plot (plt.scatter)")
axes[0, 2].set_xlabel("Sepal Length")
axes[0, 2].set_ylabel("Petal Length")

# Function 4: plt.hist() - Histogram
axes[1, 0].hist(iris_df['sepal length (cm)'], bins=20, color='orange', edgecolor='black')
axes[1, 0].set_title("4. Histogram (plt.hist)")
axes[1, 0].set_xlabel("Sepal Length")
axes[1, 0].set_ylabel("Frequency")

# Function 5: plt.pie() - Pie chart
sizes = iris_df['species'].value_counts()
axes[1, 1].pie(sizes, labels=sizes.index, autopct='%1.1f%%',
               colors=['#ff9999', '#66b3ff', '#99ff99'])
axes[1, 1].set_title("5. Pie Chart (plt.pie)")

# Hide extra subplot
axes[1, 2].axis('off')

plt.tight_layout()
plt.savefig('matplotlib_plots.png', dpi=100, bbox_inches='tight')
plt.show()
print("✅ Matplotlib: 5 plots created")


# ============================================================
# 2. Seaborn - Statistical Visualization
# ============================================================
print("\n--- 2. Seaborn (Statistical Visualization) ---")

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Seaborn - 5 Plot Types", fontsize=16, fontweight='bold')

# Function 1: sns.boxplot() - Box plot
sns.boxplot(data=tips, x='day', y='total_bill', ax=axes[0, 0], palette='Set2')
axes[0, 0].set_title("1. Box Plot (sns.boxplot)")

# Function 2: sns.heatmap() - Heatmap
corr_matrix = iris_df.iloc[:, :4].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', ax=axes[0, 1])
axes[0, 1].set_title("2. Heatmap (sns.heatmap)")

# Function 3: sns.histplot() - Distribution plot
sns.histplot(data=tips, x='total_bill', hue='sex', kde=True, ax=axes[0, 2])
axes[0, 2].set_title("3. Histogram + KDE (sns.histplot)")

# Function 4: sns.scatterplot() - Scatter with hue
sns.scatterplot(data=iris_df, x='sepal length (cm)', y='sepal width (cm)',
                hue='species', ax=axes[1, 0], palette='deep')
axes[1, 0].set_title("4. Scatter Plot (sns.scatterplot)")

# Function 5: sns.barplot() - Bar with error bars
sns.barplot(data=tips, x='day', y='tip', ax=axes[1, 1], palette='muted')
axes[1, 1].set_title("5. Bar Plot (sns.barplot)")

axes[1, 2].axis('off')
plt.tight_layout()
plt.savefig('seaborn_plots.png', dpi=100, bbox_inches='tight')
plt.show()
print("✅ Seaborn: 5 plots created")


# ============================================================
# 3. Plotly - Interactive Visualization
# ============================================================
print("\n--- 3. Plotly (Interactive Visualization) ---")

# Function 1: px.scatter() - Interactive scatter
fig1 = px.scatter(iris_df,
                  x='sepal length (cm)', y='petal length (cm)',
                  color='species',
                  title="1. Interactive Scatter (px.scatter) - Iris Dataset",
                  labels={'sepal length (cm)': 'Sepal Length',
                          'petal length (cm)': 'Petal Length'})
fig1.show()

# Function 2: px.bar() - Interactive bar chart
daily_tips = tips.groupby('day')['total_bill'].mean().reset_index()
fig2 = px.bar(daily_tips, x='day', y='total_bill',
              title="2. Interactive Bar Chart (px.bar) - Avg Bill by Day",
              color='day')
fig2.show()

# Function 3: px.histogram() - Interactive histogram
fig3 = px.histogram(tips, x='total_bill', nbins=30, color='sex',
                    title="3. Interactive Histogram (px.histogram) - Total Bill")
fig3.show()

# Function 4: px.box() - Interactive box plot
fig4 = px.box(tips, x='day', y='total_bill', color='sex',
              title="4. Interactive Box Plot (px.box) - Bill by Day & Gender")
fig4.show()

# Function 5: px.line() - Interactive line chart
flights_pivot = flights.pivot(index='month', columns='year', values='passengers')
fig5 = px.line(flights, x='month', y='passengers', color='year',
               title="5. Interactive Line Chart (px.line) - Flight Passengers")
fig5.show()

print("✅ Plotly: 5 interactive plots created (opened in browser)")


# ============================================================
# 4. Pandas Built-in Plotting
# ============================================================
print("\n--- 4. Pandas (Built-in Plotting) ---")

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Pandas Built-in Plots - 5 Types", fontsize=16, fontweight='bold')

# Function 1: df.plot.line() - Line plot
flights_yearly = flights.groupby('year')['passengers'].sum()
flights_yearly.plot.line(ax=axes[0, 0], marker='o', color='steelblue')
axes[0, 0].set_title("1. Line Plot (df.plot.line)")
axes[0, 0].set_ylabel("Total Passengers")

# Function 2: df.plot.bar() - Bar chart
tips.groupby('sex')['tip'].mean().plot.bar(ax=axes[0, 1], color=['#FF6B6B', '#4ECDC4'])
axes[0, 1].set_title("2. Bar Chart (df.plot.bar)")
axes[0, 1].set_ylabel("Average Tip")

# Function 3: df.plot.hist() - Histogram
iris_df['petal length (cm)'].plot.hist(ax=axes[0, 2], bins=20, edgecolor='black', color='orchid')
axes[0, 2].set_title("3. Histogram (df.plot.hist)")

# Function 4: df.plot.scatter() - Scatter plot
tips.plot.scatter(x='total_bill', y='tip', ax=axes[1, 0], alpha=0.6, color='coral')
axes[1, 0].set_title("4. Scatter Plot (df.plot.scatter)")

# Function 5: df.plot.box() - Boxplot
iris_df.iloc[:, :4].plot.box(ax=axes[1, 1])
axes[1, 1].set_title("5. Box Plot (df.plot.box)")
axes[1, 1].tick_params(axis='x', rotation=45)

axes[1, 2].axis('off')
plt.tight_layout()
plt.savefig('pandas_plots.png', dpi=100, bbox_inches='tight')
plt.show()
print("✅ Pandas Plotting: 5 plots created")


# ============================================================
# 5. Altair - Declarative Visualization
# ============================================================
print("\n--- 5. Altair (Declarative Visualization) ---")

try:
    import altair as alt

    # Function 1: mark_point() - Scatter plot
    chart1 = alt.Chart(iris_df).mark_point().encode(
        x='sepal length (cm)',
        y='sepal width (cm)',
        color='species'
    ).properties(title="1. Altair Scatter - Iris Sepal", width=400, height=300)

    # Function 2: mark_bar() - Bar chart
    tip_summary = tips.groupby('day')['tip'].mean().reset_index()
    chart2 = alt.Chart(tip_summary).mark_bar().encode(
        x='day',
        y='tip',
        color='day'
    ).properties(title="2. Altair Bar - Tips by Day", width=400, height=300)

    # Function 3: mark_line() - Line chart
    yearly = flights.groupby('year')['passengers'].sum().reset_index()
    chart3 = alt.Chart(yearly).mark_line(point=True).encode(
        x='year:O',
        y='passengers:Q'
    ).properties(title="3. Altair Line - Passengers by Year", width=400, height=300)

    # Function 4: mark_boxplot() - Box plot
    chart4 = alt.Chart(tips).mark_boxplot().encode(
        x='day:O',
        y='total_bill:Q',
        color='day:N'
    ).properties(title="4. Altair Boxplot - Bills by Day", width=400, height=300)

    # Function 5: Faceted chart
    chart5 = alt.Chart(iris_df).mark_point().encode(
        x='sepal length (cm):Q',
        y='petal length (cm):Q',
        color='species:N'
    ).facet(facet='species:N', columns=3).properties(
        title="5. Altair Facet - Iris by Species"
    )

    # Save charts
    chart1.save('altair_scatter.html')
    chart2.save('altair_bar.html')
    chart3.save('altair_line.html')
    chart4.save('altair_box.html')
    chart5.save('altair_facet.html')
    print("✅ Altair: 5 interactive charts saved as HTML files")

except ImportError:
    print("⚠️ Altair not installed. Run: pip install altair")
    print("   Would create: scatter, bar, line, boxplot, faceted charts")

print("\n✅ Data Visualization Python - COMPLETE!")
print("   Static plots saved as PNG files")
print("   Interactive Plotly/Altair charts opened in browser")
