# ============================================================
# TIME SERIES DATA ANALYSIS & ARIMA MODEL IN PYTHON
# Dataset: AirPassengers (monthly airline passengers 1949-1960)
# Beginner-friendly with clear explanations
# ============================================================

# pip install statsmodels matplotlib pandas numpy

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Time series specific tools
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error

print("=" * 60)
print("  TIME SERIES ANALYSIS & ARIMA MODEL IN PYTHON")
print("=" * 60)


# ============================================================
# STEP 1: LOAD AND EXPLORE THE DATA
# ============================================================
print("\n--- STEP 1: Load & Explore Data ---")

# AirPassengers dataset - monthly international airline passengers
# Manually creating it (famous dataset)
# Source: Box & Jenkins (1976)
data = [112,118,132,129,121,135,148,148,136,119,104,118,
        115,126,141,135,125,149,170,170,158,133,114,140,
        145,150,178,163,172,178,199,199,184,162,146,166,
        171,180,193,181,183,218,230,242,209,191,172,194,
        196,196,236,235,229,243,264,272,237,211,180,201,
        204,188,235,227,234,264,302,293,259,229,203,229,
        242,233,267,269,270,315,364,347,312,274,237,278,
        284,277,317,313,318,374,413,405,355,306,271,306,
        315,301,356,348,355,422,465,467,404,347,305,336,
        340,318,362,348,363,435,491,505,404,359,310,337,
        360,342,406,396,420,472,548,559,463,407,362,405,
        417,391,419,461,472,535,622,606,508,461,390,432]

# Create a time index (monthly from Jan 1949 to Dec 1960)
dates = pd.date_range(start='1949-01', periods=144, freq='MS')
ts = pd.Series(data, index=dates, name='Passengers')

print(f"Dataset: Monthly Airline Passengers (1949-1960)")
print(f"Total observations: {len(ts)}")
print(f"First 6 months:\n{ts.head(6)}")
print(f"\nBasic Statistics:")
print(ts.describe())


# ============================================================
# STEP 2: VISUALIZE THE TIME SERIES
# ============================================================
print("\n--- STEP 2: Visualize the Time Series ---")

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle("Time Series Analysis - Airline Passengers", fontsize=14)

# Plot 1: Raw time series
axes[0, 0].plot(ts, color='steelblue', linewidth=1.5)
axes[0, 0].set_title("Raw Data: Monthly Passengers")
axes[0, 0].set_xlabel("Year")
axes[0, 0].set_ylabel("Passengers (thousands)")

# Plot 2: Moving average (smoothing)
ma_12 = ts.rolling(window=12).mean()  # 12-month moving average
axes[0, 1].plot(ts, alpha=0.5, label='Raw', color='lightblue')
axes[0, 1].plot(ma_12, color='red', linewidth=2, label='12-Month Moving Avg')
axes[0, 1].set_title("Raw Data + 12-Month Moving Average")
axes[0, 1].legend()

# Plot 3: Yearly boxplot (to see seasonality)
ts_df = ts.to_frame()
ts_df['year'] = ts_df.index.year
ts_df['month'] = ts_df.index.month
monthly_avg = ts_df.groupby('month')['Passengers'].mean()
axes[1, 0].bar(monthly_avg.index, monthly_avg.values, color='orange', edgecolor='black')
axes[1, 0].set_title("Average Passengers by Month (Seasonality)")
axes[1, 0].set_xlabel("Month")
axes[1, 0].set_xticks(range(1, 13))
axes[1, 0].set_xticklabels(['J','F','M','A','M','J','J','A','S','O','N','D'])

# Plot 4: Year-over-year growth
yearly = ts.resample('YE').sum()
axes[1, 1].bar(yearly.index.year, yearly.values, color='green', edgecolor='black')
axes[1, 1].set_title("Total Passengers Per Year")
axes[1, 1].set_xlabel("Year")
axes[1, 1].set_ylabel("Total Passengers")

plt.tight_layout()
plt.savefig('ts_exploration.png', dpi=100)
plt.show()
print("✅ Step 2: Visualization complete")


# ============================================================
# STEP 3: TIME SERIES DECOMPOSITION
# Breaks down the series into: Trend + Seasonality + Residual
# ============================================================
print("\n--- STEP 3: Time Series Decomposition ---")
print("Breaking the series into: Trend + Seasonality + Residual")

# Use log transform to stabilize variance
ts_log = np.log(ts)

# Decompose: 'multiplicative' for data that grows exponentially
decomposition = seasonal_decompose(ts_log, model='additive', period=12)

fig, axes = plt.subplots(4, 1, figsize=(12, 10))
fig.suptitle("Time Series Decomposition (Log Scale)", fontsize=14)

decomposition.observed.plot(ax=axes[0], color='blue')
axes[0].set_ylabel("Observed")

decomposition.trend.plot(ax=axes[1], color='red')
axes[1].set_ylabel("Trend")

decomposition.seasonal.plot(ax=axes[2], color='green')
axes[2].set_ylabel("Seasonal")

decomposition.resid.plot(ax=axes[3], color='purple')
axes[3].set_ylabel("Residual")

plt.tight_layout()
plt.savefig('ts_decomposition.png', dpi=100)
plt.show()
print("✅ Step 3: Decomposition complete")


# ============================================================
# STEP 4: STATIONARITY TEST
# ARIMA requires the data to be stationary (no trend, no seasonality)
# ============================================================
print("\n--- STEP 4: Stationarity Test (ADF Test) ---")
print("Rule: p-value < 0.05 means the series IS stationary")

def check_stationarity(series, name="Series"):
    result = adfuller(series.dropna())
    print(f"\n{name}:")
    print(f"  ADF Statistic : {result[0]:.4f}")
    print(f"  p-value       : {result[1]:.4f}")
    if result[1] <= 0.05:
        print(f"  ✅ STATIONARY (p < 0.05) - Good for ARIMA!")
    else:
        print(f"  ❌ NOT STATIONARY (p > 0.05) - Need differencing")

# Test original log series
check_stationarity(ts_log, "Original Log Series")

# Apply differencing (subtract previous value) to remove trend
ts_log_diff = ts_log.diff().dropna()
check_stationarity(ts_log_diff, "After 1st Differencing (d=1)")

# Apply seasonal differencing to remove seasonality
ts_log_diff_seasonal = ts_log_diff.diff(12).dropna()
check_stationarity(ts_log_diff_seasonal, "After Seasonal Differencing (d=1, D=1)")


# ============================================================
# STEP 5: ACF AND PACF PLOTS
# These help determine ARIMA parameters (p, d, q)
# ============================================================
print("\n--- STEP 5: ACF & PACF Plots ---")
print("ACF  = helps determine q (MA order)")
print("PACF = helps determine p (AR order)")

fig, axes = plt.subplots(2, 1, figsize=(12, 7))
fig.suptitle("ACF and PACF of Differenced Series", fontsize=14)

plot_acf(ts_log_diff_seasonal, lags=30, ax=axes[0])
axes[0].set_title("ACF - Autocorrelation Function")

plot_pacf(ts_log_diff_seasonal, lags=30, ax=axes[1])
axes[1].set_title("PACF - Partial Autocorrelation Function")

plt.tight_layout()
plt.savefig('ts_acf_pacf.png', dpi=100)
plt.show()
print("✅ Step 5: ACF/PACF plots complete")


# ============================================================
# STEP 6: ARIMA MODEL
# ARIMA(p, d, q):
#   p = number of autoregressive terms (look at PACF)
#   d = number of differences needed
#   q = number of moving average terms (look at ACF)
# ============================================================
print("\n--- STEP 6: ARIMA Model ---")
print("Building ARIMA(2, 1, 2) on log-transformed data\n")

# Work on log-transformed series (easier for multiplicative patterns)
# Split: last 12 months for testing
train_ts = ts_log[:-12]
test_ts  = ts_log[-12:]

print(f"Training: {len(train_ts)} observations")
print(f"Testing : {len(test_ts)} observations (last 12 months)")

# --- Fit ARIMA Model ---
# p=2 (AR terms), d=1 (differencing), q=2 (MA terms)
arima_model = ARIMA(train_ts, order=(2, 1, 2))
arima_fitted = arima_model.fit()

print("\nARIMA Model Summary:")
print(arima_fitted.summary())

# --- Forecast ---
# Forecast the next 12 months
forecast_result = arima_fitted.forecast(steps=12)
forecast_log = forecast_result

# Convert back from log scale to original scale
forecast_original = np.exp(forecast_log)
test_original = np.exp(test_ts)

# --- Calculate Error ---
rmse = np.sqrt(mean_squared_error(test_original, forecast_original))
mape = np.mean(np.abs((test_original - forecast_original) / test_original)) * 100
print(f"\nForecast Performance:")
print(f"  RMSE : {rmse:.2f} (average error in number of passengers)")
print(f"  MAPE : {mape:.2f}% (average % error)")

# --- Compare actual vs forecast ---
print("\nActual vs Forecasted Passengers:")
comparison = pd.DataFrame({
    'Actual':    test_original.values,
    'Forecast':  forecast_original.values,
    'Diff':      (test_original.values - forecast_original.values)
}, index=test_original.index)
print(comparison.round(1))

# --- Visualize ---
fig, axes = plt.subplots(2, 1, figsize=(12, 8))
fig.suptitle("ARIMA Model - Airline Passengers Forecast", fontsize=14)

# Plot 1: Full history + forecast (log scale)
axes[0].plot(train_ts, label='Training Data', color='blue')
axes[0].plot(test_ts, label='Actual (Test)', color='green')
axes[0].plot(test_ts.index, forecast_log, label='ARIMA Forecast',
             color='red', linestyle='--', marker='o')
axes[0].set_title("ARIMA Forecast vs Actual (Log Scale)")
axes[0].legend()
axes[0].set_ylabel("Log(Passengers)")

# Plot 2: Original scale comparison
axes[1].plot(ts[-24:], label='Actual Last 24 Months', color='blue', linewidth=2)
axes[1].plot(test_ts.index, forecast_original,
             label='Forecast', color='red', linestyle='--',
             marker='o', linewidth=2)
axes[1].set_title("Actual vs Forecasted Passengers (Original Scale)")
axes[1].legend()
axes[1].set_ylabel("Passengers (thousands)")
axes[1].set_xlabel("Year")

plt.tight_layout()
plt.savefig('arima_forecast.png', dpi=100)
plt.show()

print("\n✅ ARIMA Model Complete!")
print("\n" + "=" * 60)
print("TIME SERIES ANALYSIS COMPLETE!")
print("Saved: ts_exploration.png, ts_decomposition.png,")
print("       ts_acf_pacf.png, arima_forecast.png")
print("=" * 60)
