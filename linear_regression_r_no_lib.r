# Data
x <- c(1, 2, 3, 4, 5)
y <- c(40, 50, 60, 70, 80)

# Step 1: Mean
mean_x <- mean(x)
mean_y <- mean(y)

# Step 2: Numerator
numerator <- sum((x - mean_x) * (y - mean_y))

# Step 3: Denominator
denominator <- sum((x - mean_x)^2)

# Step 4: Slope (m)
m <- numerator / denominator

# Step 5: Intercept (b)
b <- mean_y - (m * mean_x)

# Print results
cat("Slope (m):", m, "\n")
cat("Intercept (b):", b, "\n")

# Step 6: Prediction
new_x <- 6
prediction <- m * new_x + b

cat("Prediction for x=6:", prediction, "\n")