# ============================================================
# REGRESSION MODELS IN R
# 1. Simple Linear Regression
# 2. Logistic Regression
# 3. Multiple Linear Regression
# Using built-in datasets with beginner-friendly explanations
# ============================================================

# Install if needed:
# install.packages(c("ggplot2", "caret", "ROCR", "car"))

library(ggplot2)
library(caret)

cat("============================================================\n")
cat("  REGRESSION MODELS IN R\n")
cat("============================================================\n")


# ============================================================
# PART 1: SIMPLE LINEAR REGRESSION
# Goal: Predict ONE output using ONE input
# Dataset: cars (speed vs stopping distance)
# ============================================================
cat("\n============================================================\n")
cat("PART 1: SIMPLE LINEAR REGRESSION\n")
cat("============================================================\n")
cat("Goal: Predict Stopping Distance from Car Speed\n\n")

# Load built-in cars dataset
data(cars)
cat("Dataset: cars (50 observations)\n")
cat("First 5 rows:\n")
print(head(cars))

# --- Explore the data ---
cat("\nBasic Statistics:\n")
print(summary(cars))

# --- Split into train/test ---
set.seed(42)
train_idx <- createDataPartition(cars$dist, p = 0.8, list = FALSE)
train_data <- cars[train_idx, ]
test_data  <- cars[-train_idx, ]
cat("\nTrain size:", nrow(train_data), "Test size:", nrow(test_data), "\n")

# --- Build the model ---
# lm(outcome ~ predictor, data = dataset)
slr_model <- lm(dist ~ speed, data = train_data)

# --- Model Summary ---
cat("\nModel Summary:\n")
print(summary(slr_model))

# --- Extract key values ---
intercept <- coef(slr_model)[1]
slope     <- coef(slr_model)[2]
r_sq      <- summary(slr_model)$r.squared

cat(sprintf("\nFormula: Distance = %.2f + %.2f × Speed\n", intercept, slope))
cat(sprintf("R² = %.4f → Model explains %.1f%% of variation in distance\n",
            r_sq, r_sq * 100))

# --- Predictions ---
test_data$predicted <- predict(slr_model, newdata = test_data)
rmse <- sqrt(mean((test_data$dist - test_data$predicted)^2))
cat(sprintf("RMSE = %.4f (average error in feet)\n", rmse))

# --- Visualize ---
par(mfrow = c(1, 2))

# Scatter + Regression Line
plot(cars$speed, cars$dist,
     main = "Simple Linear Regression\nSpeed vs Stopping Distance",
     xlab = "Speed (mph)", ylab = "Stopping Distance (ft)",
     pch = 19, col = "steelblue")
abline(slr_model, col = "red", lwd = 2)
legend("topleft", legend = c("Actual", "Regression Line"),
       col = c("steelblue", "red"), pch = c(19, NA), lty = c(NA, 1))

# Residual Plot
residuals_val <- residuals(slr_model)
plot(fitted(slr_model), residuals_val,
     main = "Residual Plot",
     xlab = "Fitted Values", ylab = "Residuals",
     pch = 19, col = "darkgreen")
abline(h = 0, col = "red", lty = 2)

cat("✅ Simple Linear Regression Complete!\n")


# ============================================================
# PART 2: LOGISTIC REGRESSION
# Goal: Predict a CATEGORY (Yes/No)
# Dataset: Pima Indians Diabetes (from mlbench)
# ============================================================
cat("\n============================================================\n")
cat("PART 2: LOGISTIC REGRESSION\n")
cat("============================================================\n")
cat("Goal: Predict if patient has Diabetes (1=Yes, 0=No)\n\n")

# Use built-in infert dataset as example (fertility study)
# Or create a clean example with mtcars (am = automatic/manual)
data(mtcars)
cat("Dataset: mtcars - Predicting Transmission Type\n")
cat("0 = Automatic, 1 = Manual\n\n")

# Prepare data
log_data <- mtcars[, c("am", "mpg", "wt", "hp")]
log_data$am <- factor(log_data$am, labels = c("Automatic", "Manual"))

cat("First 5 rows:\n")
print(head(log_data))
cat("\nClass distribution:\n")
print(table(log_data$am))

# --- Split data ---
set.seed(42)
train_idx <- createDataPartition(log_data$am, p = 0.75, list = FALSE)
train_log <- log_data[train_idx, ]
test_log  <- log_data[-train_idx, ]

# --- Build Logistic Regression ---
# glm with family = binomial is logistic regression
log_model <- glm(am ~ mpg + wt + hp,
                 data = train_log,
                 family = binomial(link = "logit"))

cat("\nModel Summary:\n")
print(summary(log_model))

# --- Predictions ---
# predict() returns log-odds; type="response" gives probabilities
prob_pred <- predict(log_model, newdata = test_log, type = "response")
class_pred <- ifelse(prob_pred > 0.5, "Manual", "Automatic")

# --- Evaluate ---
actual <- as.character(test_log$am)
accuracy <- mean(class_pred == actual)
cat(sprintf("\nAccuracy: %.4f → Correctly predicted %.1f%% of cases\n",
            accuracy, accuracy * 100))

# Confusion Matrix
cat("\nConfusion Matrix:\n")
cm <- table(Predicted = class_pred, Actual = actual)
print(cm)

# Odds Ratios (easy interpretation)
cat("\nOdds Ratios (how each feature affects probability of Manual):\n")
print(round(exp(coef(log_model)), 4))
cat("Odds Ratio > 1 means higher probability of Manual\n")
cat("Odds Ratio < 1 means lower probability of Manual\n")

# --- Visualize ---
par(mfrow = c(1, 2))

# Probability vs Weight
plot_data <- data.frame(
  wt = seq(min(mtcars$wt), max(mtcars$wt), length.out = 100),
  mpg = mean(mtcars$mpg),
  hp = mean(mtcars$hp)
)
plot_data$prob <- predict(log_model, newdata = plot_data, type = "response")
plot(plot_data$wt, plot_data$prob,
     type = "l", col = "blue", lwd = 2,
     main = "Probability of Manual vs Weight",
     xlab = "Weight (1000 lbs)", ylab = "P(Manual Transmission)")
abline(h = 0.5, col = "red", lty = 2)

# Actual probabilities scatter
plot(prob_pred,
     col = ifelse(actual == "Manual", "blue", "red"),
     pch = 19, ylim = c(0, 1),
     main = "Predicted Probabilities",
     xlab = "Observation", ylab = "P(Manual)")
abline(h = 0.5, lty = 2, col = "black")
legend("topright", legend = c("Manual", "Automatic"),
       col = c("blue", "red"), pch = 19)

cat("✅ Logistic Regression Complete!\n")


# ============================================================
# PART 3: MULTIPLE LINEAR REGRESSION
# Goal: Predict ONE output using MULTIPLE inputs
# Dataset: mtcars (predict mpg from multiple features)
# ============================================================
cat("\n============================================================\n")
cat("PART 3: MULTIPLE LINEAR REGRESSION\n")
cat("============================================================\n")
cat("Goal: Predict Car MPG from Multiple Features\n\n")

data(mtcars)
cat("Features used: cyl, disp, hp, wt, gear\n")
cat("Target: mpg (miles per gallon)\n\n")

# --- Explore correlations ---
cat("Correlations with MPG:\n")
cor_with_mpg <- cor(mtcars)[, "mpg"]
print(round(cor_with_mpg, 3))

# --- Split data ---
set.seed(42)
train_idx <- createDataPartition(mtcars$mpg, p = 0.8, list = FALSE)
train_mlr <- mtcars[train_idx, ]
test_mlr  <- mtcars[-train_idx, ]

# --- Build Multiple Linear Regression ---
mlr_model <- lm(mpg ~ cyl + disp + hp + wt + gear,
                data = train_mlr)

# --- Full Summary ---
cat("\nModel Summary:\n")
sm <- summary(mlr_model)
print(sm)

# --- Key Metrics ---
cat(sprintf("\nR² = %.4f → Model explains %.1f%% of variation in MPG\n",
            sm$r.squared, sm$r.squared * 100))
cat(sprintf("Adjusted R² = %.4f (penalizes for too many features)\n",
            sm$adj.r.squared))

# --- Predictions ---
test_mlr$predicted <- predict(mlr_model, newdata = test_mlr)
rmse <- sqrt(mean((test_mlr$mpg - test_mlr$predicted)^2))
cat(sprintf("RMSE = %.4f mpg (average error)\n", rmse))

# --- Which features are most important? ---
cat("\nFeature Importance (p-values < 0.05 = significant):\n")
coef_table <- summary(mlr_model)$coefficients
print(round(coef_table, 4))

# --- Check for multicollinearity (VIF) ---
# High VIF (>5) means variables are correlated with each other
tryCatch({
  library(car)
  cat("\nVariance Inflation Factor (VIF) - check multicollinearity:\n")
  vif_vals <- vif(mlr_model)
  print(round(vif_vals, 3))
  cat("VIF > 5 = potential multicollinearity problem\n")
}, error = function(e) {
  cat("(car package not available - skipping VIF)\n")
})

# --- Visualize ---
par(mfrow = c(2, 2))

# Actual vs Predicted
plot(test_mlr$mpg, test_mlr$predicted,
     main = "Actual vs Predicted MPG",
     xlab = "Actual MPG", ylab = "Predicted MPG",
     pch = 19, col = "steelblue")
abline(0, 1, col = "red", lwd = 2)
legend("topleft", legend = "Perfect fit line", col = "red", lty = 1)

# Standard regression diagnostic plots
plot(mlr_model)

cat("\n✅ Multiple Linear Regression Complete!\n")

cat("\n============================================================\n")
cat("ALL REGRESSION MODELS COMPLETE!\n")
cat("============================================================\n")
