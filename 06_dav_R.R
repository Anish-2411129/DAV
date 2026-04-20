# ============================================================
# DAV - DATA ANALYSIS AND VISUALIZATION USING R
# Specific Dataset: mtcars + iris (built-in R datasets)
# Full end-to-end exploratory data analysis
# ============================================================

# Install if needed:
# install.packages(c("ggplot2", "dplyr", "tidyr", "corrplot", "GGally"))

library(ggplot2)
library(dplyr)
library(tidyr)
library(corrplot)

cat("============================================================\n")
cat("  DAV: DATA ANALYSIS & VISUALIZATION IN R\n")
cat("  Dataset: mtcars (Motor Trend Car Road Tests)\n")
cat("============================================================\n")


# ============================================================
# PART 1: LOAD AND UNDERSTAND THE DATA
# ============================================================
cat("\n--- PART 1: Load & Understand the Dataset ---\n")

data(mtcars)

# Add car names as a column
mtcars$car_name <- rownames(mtcars)
rownames(mtcars) <- NULL

# Add categorical version of cylinders
mtcars$cyl_f <- factor(mtcars$cyl, labels = c("4-cyl", "6-cyl", "8-cyl"))

# Add transmission label
mtcars$transmission <- factor(mtcars$am, labels = c("Automatic", "Manual"))

cat(sprintf("Dataset Shape: %d rows × %d columns\n", nrow(mtcars), ncol(mtcars)))

cat("\nColumn Names and Types:\n")
str(mtcars[, c("mpg", "cyl", "hp", "wt", "qsec", "am", "gear")])

cat("\nFirst 6 Rows:\n")
print(head(mtcars[, c("car_name", "mpg", "cyl", "hp", "wt", "transmission")]))

cat("\nDataset Summary:\n")
print(summary(mtcars[, c("mpg", "cyl", "hp", "wt", "qsec")]))

cat("\nMissing Values:\n")
missing_vals <- sapply(mtcars, function(x) sum(is.na(x)))
cat(ifelse(sum(missing_vals) == 0, "No missing values found! ✅\n",
           paste("Missing values:", missing_vals[missing_vals > 0], "\n")))


# ============================================================
# PART 2: UNIVARIATE ANALYSIS
# ============================================================
cat("\n--- PART 2: Univariate Analysis ---\n")

# MPG Statistics
cat("MPG (Miles Per Gallon) Statistics:\n")
cat(sprintf("  Mean   : %.2f mpg\n",   mean(mtcars$mpg)))
cat(sprintf("  Median : %.2f mpg\n",   median(mtcars$mpg)))
cat(sprintf("  Std Dev: %.2f mpg\n",   sd(mtcars$mpg)))
cat(sprintf("  Min    : %.2f mpg\n",   min(mtcars$mpg)))
cat(sprintf("  Max    : %.2f mpg\n",   max(mtcars$mpg)))
cat(sprintf("  Skewness: %.3f\n",
            (mean(mtcars$mpg) - median(mtcars$mpg)) / sd(mtcars$mpg)))

# Cylinder distribution
cat("\nCylinder Distribution:\n")
cyl_table <- table(mtcars$cyl_f)
for (i in seq_along(cyl_table)) {
  pct <- cyl_table[i] / nrow(mtcars) * 100
  cat(sprintf("  %-8s: %2d cars (%.1f%%)\n",
              names(cyl_table)[i], cyl_table[i], pct))
}

# Transmission distribution
cat("\nTransmission Type:\n")
trans_table <- table(mtcars$transmission)
for (i in seq_along(trans_table)) {
  pct <- trans_table[i] / nrow(mtcars) * 100
  cat(sprintf("  %-12s: %2d cars (%.1f%%)\n",
              names(trans_table)[i], trans_table[i], pct))
}


# ============================================================
# PART 3: BIVARIATE ANALYSIS
# ============================================================
cat("\n--- PART 3: Bivariate Analysis ---\n")

# MPG by transmission
cat("Average MPG by Transmission:\n")
mpg_by_trans <- mtcars %>%
  group_by(transmission) %>%
  summarise(
    n = n(),
    mean_mpg = mean(mpg),
    sd_mpg   = sd(mpg),
    .groups  = "drop"
  )
print(mpg_by_trans)

# T-test: Is MPG significantly different by transmission?
auto_mpg   <- mtcars$mpg[mtcars$am == 0]
manual_mpg <- mtcars$mpg[mtcars$am == 1]
t_result   <- t.test(manual_mpg, auto_mpg)
cat(sprintf("\nT-test (Manual vs Automatic MPG): t=%.3f, p=%.4f\n",
            t_result$statistic, t_result$p.value))
cat(ifelse(t_result$p.value < 0.05,
           "→ Significant difference in MPG (p < 0.05)\n",
           "→ No significant difference in MPG\n"))

# MPG by number of cylinders
cat("\nAverage MPG by Cylinders:\n")
mpg_by_cyl <- mtcars %>%
  group_by(cyl_f) %>%
  summarise(mean_mpg = mean(mpg), sd_mpg = sd(mpg), n = n(), .groups = "drop")
print(mpg_by_cyl)

# Correlation analysis
cat("\nCorrelation with MPG (numeric variables):\n")
num_cols <- c("mpg", "cyl", "disp", "hp", "drat", "wt", "qsec", "gear")
cor_with_mpg <- cor(mtcars[, num_cols])["mpg", ]
cor_sorted   <- sort(cor_with_mpg[-1], decreasing = TRUE)
for (var in names(cor_sorted)) {
  direction <- ifelse(cor_sorted[var] > 0, "↑ Positive", "↓ Negative")
  cat(sprintf("  %-6s: r = %6.3f  %s\n", var, cor_sorted[var], direction))
}


# ============================================================
# PART 4: COMPREHENSIVE VISUALIZATIONS
# ============================================================
cat("\n--- PART 4: Creating Visualization Dashboard ---\n")

# Set up multi-panel plot
par(mfrow = c(3, 3), mar = c(4, 4, 3, 1), oma = c(0, 0, 3, 0))

# Plot 1: MPG Histogram
hist(mtcars$mpg, breaks = 12, col = "steelblue", border = "white",
     main = "1. MPG Distribution", xlab = "MPG", ylab = "Frequency")
abline(v = mean(mtcars$mpg), col = "red", lwd = 2, lty = 2)
legend("topright", legend = paste("Mean:", round(mean(mtcars$mpg), 1)),
       col = "red", lty = 2, cex = 0.8)

# Plot 2: Cylinder Pie Chart
cyl_counts <- table(mtcars$cyl_f)
pie(cyl_counts, labels = paste(names(cyl_counts), "\n(", cyl_counts, ")", sep = ""),
    col = c("#3498DB", "#F39C12", "#E74C3C"),
    main = "2. Car Cylinder Distribution")

# Plot 3: MPG by Transmission (Boxplot)
boxplot(mpg ~ transmission, data = mtcars,
        main = "3. MPG by Transmission",
        xlab = "Transmission", ylab = "MPG",
        col = c("#E74C3C", "#2ECC71"))

# Plot 4: HP vs MPG Scatter
plot(mtcars$hp, mtcars$mpg,
     main = "4. Horsepower vs MPG",
     xlab = "Horsepower", ylab = "MPG",
     col = as.integer(mtcars$cyl_f) + 1,
     pch = 19, cex = 1.2)
abline(lm(mpg ~ hp, data = mtcars), col = "black", lwd = 2)
legend("topright", legend = levels(mtcars$cyl_f),
       col = 2:4, pch = 19, cex = 0.8)

# Plot 5: Weight vs MPG
plot(mtcars$wt, mtcars$mpg,
     main = "5. Weight vs MPG",
     xlab = "Weight (1000 lbs)", ylab = "MPG",
     pch = 19, col = "steelblue", cex = 1.2)
abline(lm(mpg ~ wt, data = mtcars), col = "red", lwd = 2)
r_sq <- summary(lm(mpg ~ wt, data = mtcars))$r.squared
legend("topright", legend = paste("R² =", round(r_sq, 3)),
       bty = "n", cex = 0.9)

# Plot 6: MPG by Cylinder (Boxplot)
boxplot(mpg ~ cyl_f, data = mtcars,
        main = "6. MPG by Cylinders",
        xlab = "Cylinders", ylab = "MPG",
        col = c("#3498DB", "#F39C12", "#E74C3C"))

# Plot 7: Horsepower Histogram
hist(mtcars$hp, breaks = 12,
     col = "coral", border = "white",
     main = "7. Horsepower Distribution",
     xlab = "Horsepower", ylab = "Frequency")

# Plot 8: Gear Distribution Bar Chart
gear_counts <- table(mtcars$gear)
barplot(gear_counts,
        main = "8. Gear Count Distribution",
        xlab = "Number of Gears", ylab = "Count",
        col = c("#9B59B6", "#1ABC9C", "#E67E22"),
        names.arg = paste(names(gear_counts), "gears"))

# Plot 9: Weight vs HP colored by MPG
hp_cat <- cut(mtcars$hp, breaks = 3, labels = c("Low HP", "Mid HP", "High HP"))
plot(mtcars$wt, mtcars$hp,
     main = "9. Weight vs HP",
     xlab = "Weight (1000 lbs)", ylab = "Horsepower",
     pch = 19, col = c("green", "orange", "red")[as.integer(hp_cat)],
     cex = 1.2)
legend("topleft", legend = levels(hp_cat),
       col = c("green", "orange", "red"), pch = 19, cex = 0.8)

# Add overall title
mtext("mtcars Dataset - Complete EDA Dashboard",
      outer = TRUE, cex = 1.4, font = 2)

cat("✅ Multi-panel visualization complete\n")


# ============================================================
# PART 5: CORRELATION HEATMAP
# ============================================================
cat("\n--- PART 5: Correlation Heatmap ---\n")

par(mfrow = c(1, 1), mar = c(4, 4, 4, 4))
num_data <- mtcars[, c("mpg", "cyl", "disp", "hp", "drat", "wt", "qsec", "gear")]
cor_matrix <- cor(num_data)

corrplot(cor_matrix,
         method = "color",
         type = "upper",
         order = "hclust",
         addCoef.col = "black",
         tl.col = "black",
         tl.srt = 45,
         number.cex = 0.7,
         title = "Correlation Matrix of mtcars Variables",
         mar = c(0, 0, 2, 0))

cat("✅ Correlation heatmap created\n")


# ============================================================
# PART 6: GGPLOT2 ADVANCED VISUALIZATION
# ============================================================
cat("\n--- PART 6: ggplot2 Advanced Visualizations ---\n")

# Plot A: Faceted scatter plot
p_a <- ggplot(mtcars, aes(x = wt, y = mpg, color = transmission, size = hp)) +
  geom_point(alpha = 0.8) +
  geom_smooth(method = "lm", se = TRUE, linewidth = 1) +
  facet_wrap(~cyl_f) +
  scale_color_manual(values = c("Automatic" = "#E74C3C", "Manual" = "#2ECC71")) +
  labs(title = "Weight vs MPG by Cylinders",
       subtitle = "Faceted by cylinder count, colored by transmission, sized by HP",
       x = "Weight (1000 lbs)", y = "Miles Per Gallon",
       color = "Transmission", size = "Horsepower") +
  theme_minimal(base_size = 12) +
  theme(plot.title = element_text(face = "bold", size = 14))
print(p_a)
cat("A. Faceted scatter plot created\n")

# Plot B: Violin + Box combined
p_b <- ggplot(mtcars, aes(x = cyl_f, y = mpg, fill = cyl_f)) +
  geom_violin(alpha = 0.5, width = 0.8) +
  geom_boxplot(width = 0.2, alpha = 0.8) +
  geom_jitter(width = 0.1, alpha = 0.5, size = 2) +
  scale_fill_manual(values = c("#3498DB", "#F39C12", "#E74C3C")) +
  labs(title = "MPG Distribution by Cylinder Count",
       subtitle = "Violin + Boxplot + Individual points",
       x = "Cylinders", y = "Miles Per Gallon") +
  theme_minimal(base_size = 12) +
  theme(plot.title = element_text(face = "bold", size = 14),
        legend.position = "none")
print(p_b)
cat("B. Violin + box plot created\n")

# Plot C: Stacked bar - Cylinder & Transmission
p_c <- ggplot(mtcars, aes(x = cyl_f, fill = transmission)) +
  geom_bar(position = "fill", color = "white") +
  scale_fill_manual(values = c("Automatic" = "#E74C3C", "Manual" = "#2ECC71")) +
  scale_y_continuous(labels = scales::percent) +
  labs(title = "Transmission Type Proportion by Cylinders",
       x = "Cylinders", y = "Proportion",
       fill = "Transmission") +
  theme_minimal(base_size = 12) +
  theme(plot.title = element_text(face = "bold"))
print(p_c)
cat("C. Stacked proportion bar chart created\n")


# ============================================================
# PART 7: KEY INSIGHTS SUMMARY
# ============================================================
cat("\n--- PART 7: Key Insights Summary ---\n")
cat("=" * 50, "\n", sep = "")

insights <- c(
  sprintf("1. Average MPG is %.1f (range: %.1f–%.1f)", mean(mtcars$mpg), min(mtcars$mpg), max(mtcars$mpg)),
  sprintf("2. Manual cars have higher avg MPG (%.1f) than automatic (%.1f)",
          mean(manual_mpg), mean(auto_mpg)),
  sprintf("3. Weight has the strongest negative correlation with MPG (r=%.3f)",
          cor(mtcars$wt, mtcars$mpg)),
  sprintf("4. 4-cylinder cars average %.1f mpg vs 8-cylinder at %.1f mpg",
          mean(mtcars$mpg[mtcars$cyl == 4]),
          mean(mtcars$mpg[mtcars$cyl == 8])),
  sprintf("5. %d%% of cars in dataset are automatic",
          round(mean(mtcars$am == 0) * 100))
)

for (insight in insights) {
  cat(sprintf("  ✅ %s\n", insight))
}

cat("\n✅ DAV R - COMPLETE!\n")
cat("   All plots generated as graphical output windows\n")
