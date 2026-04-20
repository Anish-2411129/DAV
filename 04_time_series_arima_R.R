# ============================================================
# TIME SERIES DATA ANALYSIS & ARIMA MODEL IN R
# Dataset: AirPassengers (built-in R dataset)
# Beginner-friendly with clear explanations
# ============================================================

# Install if needed:
# install.packages(c("forecast", "tseries", "ggplot2", "zoo"))

library(forecast)   # Auto ARIMA & forecasting
library(tseries)    # ADF stationarity test
library(ggplot2)    # Visualization

cat("============================================================\n")
cat("  TIME SERIES ANALYSIS & ARIMA MODEL IN R\n")
cat("============================================================\n")


# ============================================================
# STEP 1: LOAD AND EXPLORE THE DATA
# ============================================================
cat("\n--- STEP 1: Load & Explore Data ---\n")

# AirPassengers is a built-in R dataset
data(AirPassengers)

cat("Dataset: AirPassengers (built-in R dataset)\n")
cat("Monthly international airline passengers, 1949-1960\n\n")

cat("Type of object:", class(AirPassengers), "\n")
cat("Time span:", start(AirPassengers), "to", end(AirPassengers), "\n")
cat("Frequency:", frequency(AirPassengers), "(monthly)\n")
cat("Number of observations:", length(AirPassengers), "\n")
cat("\nFirst 12 values (Year 1949):\n")
print(head(AirPassengers, 12))
cat("\nBasic Statistics:\n")
print(summary(AirPassengers))


# ============================================================
# STEP 2: VISUALIZE THE TIME SERIES
# ============================================================
cat("\n--- STEP 2: Visualize the Time Series ---\n")

par(mfrow = c(2, 2), mar = c(4, 4, 3, 1))

# Plot 1: Basic time series plot
plot(AirPassengers,
     main = "1. Monthly Airline Passengers (1949-1960)",
     xlab = "Year", ylab = "Passengers (thousands)",
     col = "steelblue", lwd = 1.5)
grid()

# Plot 2: With moving average overlay
ma_ts <- filter(AirPassengers, rep(1/12, 12), sides = 2)  # 12-month MA
plot(AirPassengers, col = "lightblue", lwd = 2,
     main = "2. Raw Data + 12-Month Moving Average",
     xlab = "Year", ylab = "Passengers")
lines(ma_ts, col = "red", lwd = 2)
legend("topleft", legend = c("Raw", "Moving Avg"),
       col = c("lightblue", "red"), lty = 1)

# Plot 3: Seasonal boxplot
boxplot(AirPassengers ~ cycle(AirPassengers),
        main = "3. Seasonal Pattern by Month",
        xlab = "Month", ylab = "Passengers",
        col = "orange",
        names = month.abb)

# Plot 4: Year-over-year bar chart
yearly_total <- tapply(AirPassengers, floor(time(AirPassengers)), sum)
barplot(yearly_total,
        main = "4. Total Passengers Per Year",
        xlab = "Year", ylab = "Total Passengers",
        col = "forestgreen")

cat("✅ Step 2: Visualization complete\n")


# ============================================================
# STEP 3: DECOMPOSE THE TIME SERIES
# Breaks into: Trend + Seasonality + Random noise
# ============================================================
cat("\n--- STEP 3: Time Series Decomposition ---\n")
cat("Decomposing into: Trend + Seasonal + Random\n")

# Log transform to stabilize variance
ts_log <- log(AirPassengers)
cat("Applied log transform to stabilize growing variance\n")

# Decompose the series
decomp <- decompose(ts_log, type = "additive")

par(mfrow = c(4, 1), mar = c(3, 4, 2, 1))
plot(decomp$x,      main = "Observed",  ylab = "Log(Passengers)", col = "blue")
plot(decomp$trend,  main = "Trend",     ylab = "Trend",           col = "red")
plot(decomp$seasonal, main = "Seasonal",  ylab = "Seasonal",        col = "green")
plot(decomp$random, main = "Residual",  ylab = "Residual",        col = "purple")

cat("✅ Step 3: Decomposition complete\n")


# ============================================================
# STEP 4: TEST FOR STATIONARITY
# ARIMA needs stationary data (constant mean & variance)
# ============================================================
cat("\n--- STEP 4: Stationarity Test (ADF Test) ---\n")
cat("Rule: p-value < 0.05 = Stationary ✅\n")
cat("      p-value > 0.05 = NOT Stationary ❌\n\n")

# Test 1: Original log series
adf1 <- adf.test(ts_log)
cat("Original Log Series:\n")
cat(sprintf("  ADF Statistic: %.4f\n", adf1$statistic))
cat(sprintf("  p-value: %.4f %s\n",
            adf1$p.value,
            ifelse(adf1$p.value < 0.05, "✅ Stationary", "❌ Not Stationary")))

# Test 2: After first differencing (removes trend)
ts_log_diff <- diff(ts_log, differences = 1)
adf2 <- adf.test(ts_log_diff)
cat("\nAfter 1st Differencing (d=1):\n")
cat(sprintf("  ADF Statistic: %.4f\n", adf2$statistic))
cat(sprintf("  p-value: %.4f %s\n",
            adf2$p.value,
            ifelse(adf2$p.value < 0.05, "✅ Stationary", "❌ Not Stationary")))

# Test 3: After seasonal differencing (removes seasonality)
ts_log_diff_s <- diff(ts_log_diff, lag = 12)
adf3 <- adf.test(ts_log_diff_s)
cat("\nAfter Seasonal Differencing (d=1, D=1):\n")
cat(sprintf("  ADF Statistic: %.4f\n", adf3$statistic))
cat(sprintf("  p-value: %.4f %s\n",
            adf3$p.value,
            ifelse(adf3$p.value < 0.05, "✅ Stationary", "❌ Not Stationary")))


# ============================================================
# STEP 5: ACF AND PACF PLOTS
# ============================================================
cat("\n--- STEP 5: ACF & PACF Plots ---\n")
cat("ACF  helps determine q (MA order)\n")
cat("PACF helps determine p (AR order)\n")

par(mfrow = c(2, 1), mar = c(4, 4, 3, 1))
acf(ts_log_diff_s, lag.max = 36,
    main = "ACF of Differenced Series",
    col = "steelblue")
pacf(ts_log_diff_s, lag.max = 36,
     main = "PACF of Differenced Series",
     col = "coral")

cat("✅ Step 5: ACF/PACF plots complete\n")


# ============================================================
# STEP 6: ARIMA MODEL - Two Approaches
# ============================================================
cat("\n--- STEP 6: ARIMA Model ---\n")

# --- Split Train / Test ---
train_ts <- window(ts_log, end = c(1959, 12))   # Up to Dec 1959
test_ts  <- window(ts_log, start = c(1960, 1))  # Jan-Dec 1960 (last 12 months)

cat(sprintf("Training: %d observations\n", length(train_ts)))
cat(sprintf("Testing : %d observations (last 12 months)\n", length(test_ts)))

# --- Method 1: Manual ARIMA(2,1,2)(1,1,1)[12] ---
# ARIMA(p,d,q)(P,D,Q)[s] for seasonal data:
# p=2, d=1, q=2 (non-seasonal)
# P=1, D=1, Q=1, s=12 (seasonal, 12 months)
cat("\n--- Method 1: Manual SARIMA(2,1,2)(1,1,1)[12] ---\n")
manual_model <- Arima(train_ts, order = c(2,1,2),
                      seasonal = list(order = c(1,1,1), period = 12))
cat("Manual SARIMA Summary:\n")
print(summary(manual_model))

# --- Method 2: Auto ARIMA (Automatically finds best p,d,q) ---
cat("\n--- Method 2: auto.arima() - Finds best parameters automatically ---\n")
auto_model <- auto.arima(train_ts, seasonal = TRUE, stepwise = TRUE, trace = FALSE)
cat("Best model found by auto.arima:\n")
print(summary(auto_model))

# --- Forecast next 12 months ---
cat("\n--- Forecasting next 12 months ---\n")
forecast_result <- forecast(auto_model, h = 12)

# Convert back from log scale
forecast_orig <- exp(forecast_result$mean)
lower_orig    <- exp(forecast_result$lower[, 2])  # 95% CI lower
upper_orig    <- exp(forecast_result$upper[, 2])  # 95% CI upper
actual_orig   <- exp(test_ts)

# --- Accuracy ---
acc_log  <- accuracy(forecast_result$mean, test_ts)
rmse_val <- sqrt(mean((actual_orig - forecast_orig)^2))
mape_val <- mean(abs((actual_orig - forecast_orig) / actual_orig)) * 100

cat(sprintf("\nForecast Accuracy:\n"))
cat(sprintf("  RMSE : %.2f passengers\n", rmse_val))
cat(sprintf("  MAPE : %.2f%%\n", mape_val))

# --- Comparison Table ---
cat("\nActual vs Forecasted (1960):\n")
comparison <- data.frame(
  Month    = month.abb,
  Actual   = round(actual_orig),
  Forecast = round(forecast_orig),
  Error    = round(actual_orig - forecast_orig)
)
print(comparison)

# --- Visualize Forecast ---
par(mfrow = c(1, 1))
plot(forecast(auto_model, h = 12),
     main = "ARIMA Forecast - Airline Passengers (Log Scale)",
     xlab = "Year", ylab = "Log(Passengers)",
     col = "steelblue", fcol = "red",
     shadecols = c("lightyellow", "lightblue"))
lines(test_ts, col = "green", lwd = 2, lty = 2)
legend("topleft",
       legend = c("Training", "Actual Test", "Forecast", "80% CI", "95% CI"),
       col = c("steelblue", "green", "red", "lightyellow", "lightblue"),
       lty = c(1, 2, 1, 1, 1), lwd = c(1, 2, 1, 3, 3))

# --- Original Scale plot ---
par(mfrow = c(1, 1))
full_actual <- exp(ts_log)
plot(window(full_actual, start = c(1958, 1)),
     main = "Actual vs ARIMA Forecast (Original Scale) - Last 3 Years",
     xlab = "Year", ylab = "Passengers (thousands)",
     col = "blue", lwd = 2, ylim = c(200, 700))
lines(as.ts(forecast_orig), col = "red", lwd = 2, lty = 2)
# Add confidence intervals
lines(as.ts(lower_orig), col = "orange", lty = 3)
lines(as.ts(upper_orig), col = "orange", lty = 3)
legend("topleft",
       legend = c("Actual", "Forecast", "95% CI"),
       col = c("blue", "red", "orange"),
       lty = c(1, 2, 3), lwd = c(2, 2, 1))

# --- Residual Diagnostics ---
cat("\n--- Residual Diagnostics ---\n")
checkresiduals(auto_model)
cat("Good model: residuals should look like white noise (no pattern)\n")

cat("\n✅ ARIMA Model Complete!\n")

cat("\n============================================================\n")
cat("TIME SERIES ANALYSIS COMPLETE!\n")
cat("============================================================\n")
