# ============================================================
# DATA ANALYTICS LIBRARY IN R
# Using 5 Libraries, 5 Functions Each
# All examples use built-in datasets
# ============================================================

# Install required packages (run once):
# install.packages(c("dplyr", "tidyr", "psych", "moments", "corrplot"))

library(dplyr)
library(tidyr)
library(psych)
library(moments)
library(corrplot)

cat("============================================================\n")
cat("  DATA ANALYTICS LIBRARY IN R\n")
cat("============================================================\n")


# ============================================================
# 1. dplyr - Data Manipulation
# ============================================================
cat("\n--- 1. dplyr (Data Manipulation) ---\n")

# Using built-in mtcars dataset
data(mtcars)

# Function 1: filter() - Select rows based on condition
heavy_cars <- filter(mtcars, wt > 3.5)
cat("1. filter() - Cars with weight > 3.5 tons:", nrow(heavy_cars), "cars\n")

# Function 2: select() - Choose specific columns
car_subset <- select(mtcars, mpg, cyl, hp)
cat("2. select() - First 3 rows of selected columns:\n")
print(head(car_subset, 3))

# Function 3: mutate() - Add new column
mtcars_new <- mutate(mtcars, kpl = mpg * 0.425)  # Convert mpg to km/litre
cat("3. mutate() - Added kpl column. First value:", round(mtcars_new$kpl[1], 2), "\n")

# Function 4: group_by() + summarise() - Group and summarize
avg_by_cyl <- mtcars %>%
  group_by(cyl) %>%
  summarise(avg_mpg = mean(mpg), count = n())
cat("4. group_by + summarise() - Avg MPG by cylinders:\n")
print(avg_by_cyl)

# Function 5: arrange() - Sort rows
sorted_cars <- arrange(mtcars, desc(mpg))
cat("5. arrange() - Top 3 fuel-efficient cars:\n")
print(head(sorted_cars[, c("mpg", "cyl", "hp")], 3))


# ============================================================
# 2. tidyr - Data Tidying
# ============================================================
cat("\n--- 2. tidyr (Data Tidying) ---\n")

# Create a messy dataset
messy_df <- data.frame(
  student = c("Alice", "Bob", "Charlie"),
  math_score    = c(85, 90, 78),
  science_score = c(88, 75, 92),
  english_score = c(70, 85, 80)
)

# Function 1: pivot_longer() - Wide to long format
long_df <- pivot_longer(messy_df,
                        cols = c(math_score, science_score, english_score),
                        names_to = "subject",
                        values_to = "score")
cat("1. pivot_longer() - Converted to long format:\n")
print(head(long_df, 5))

# Function 2: pivot_wider() - Long to wide format
wide_again <- pivot_wider(long_df, names_from = subject, values_from = score)
cat("2. pivot_wider() - Back to wide format:\n")
print(wide_again)

# Function 3: drop_na() - Remove rows with NA
df_na <- data.frame(x = c(1, 2, NA, 4), y = c("a", NA, "c", "d"))
clean_df <- drop_na(df_na)
cat("3. drop_na() - Removed NA rows. Remaining rows:", nrow(clean_df), "\n")

# Function 4: fill() - Fill missing values downward
df_fill <- data.frame(month = c("Jan", NA, NA, "Feb", NA),
                      sales = c(100, 200, 300, 400, 500))
df_filled <- fill(df_fill, month)
cat("4. fill() - Filled NA months:\n")
print(df_filled)

# Function 5: separate() - Split one column into two
df_sep <- data.frame(full_name = c("Alice Smith", "Bob Jones", "Eve Brown"))
df_split <- separate(df_sep, full_name, into = c("first", "last"), sep = " ")
cat("5. separate() - Split full_name column:\n")
print(df_split)


# ============================================================
# 3. psych - Psychological / Statistical Analysis
# ============================================================
cat("\n--- 3. psych (Statistical Analysis) ---\n")

# Using built-in iris dataset
data(iris)

# Function 1: describe() - Detailed descriptive stats
cat("1. describe() - Detailed stats for Sepal.Length:\n")
desc <- describe(iris$Sepal.Length)
print(desc[, c("mean", "sd", "median", "min", "max", "skew")])

# Function 2: describeBy() - Describe by group
cat("2. describeBy() - Mean Sepal.Length by species:\n")
by_group <- describeBy(iris$Sepal.Length, group = iris$Species, mat = TRUE)
print(by_group[, c("group1", "mean", "sd", "n")])

# Function 3: alpha() - Cronbach's alpha (internal consistency)
# Use first 4 numeric columns of iris
alpha_result <- alpha(iris[, 1:4])
cat("3. alpha() - Cronbach's Alpha:", round(alpha_result$total$raw_alpha, 4), "\n")

# Function 4: corr.test() - Correlation with significance
cat("4. corr.test() - Correlation with p-values:\n")
cor_result <- corr.test(iris[, 1:4])
cat("   Correlation matrix (rounded):\n")
print(round(cor_result$r, 3))

# Function 5: pairs.panels() - Visualization (skipping in text mode)
cat("5. pairs.panels() - Creates scatter plot matrix (visual output)\n")
# pairs.panels(iris[, 1:4], main = "Iris Pairs Panel")  # Uncomment to plot


# ============================================================
# 4. moments - Statistical Moments
# ============================================================
cat("\n--- 4. moments (Statistical Moments) ---\n")

scores <- c(55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 45, 40)

# Function 1: skewness() - Measure asymmetry
sk <- skewness(scores)
cat("1. skewness():", round(sk, 4), "(negative = left-skewed)\n")

# Function 2: kurtosis() - Measure tail heaviness
kurt <- kurtosis(scores)
cat("2. kurtosis():", round(kurt, 4), "(3 = normal distribution)\n")

# Function 3: moment() - Calculate raw moments
m2 <- moment(scores, order = 2, central = TRUE)  # variance
cat("3. moment() - 2nd central moment (variance):", round(m2, 4), "\n")

# Function 4: geary.test() - Test for normality (Geary's test)
gt <- geary.test(scores)
cat("4. geary.test() - Normality test p-value:", round(gt$p.value, 4), "\n")

# Function 5: agostino.test() - D'Agostino normality test
ag <- agostino.test(scores)
cat("5. agostino.test() - p-value:", round(ag$p.value, 4),
    ifelse(ag$p.value > 0.05, "(Normal)", "(Not Normal)"), "\n")


# ============================================================
# 5. corrplot - Correlation Visualization
# ============================================================
cat("\n--- 5. corrplot (Correlation Analysis) ---\n")

# Function 1: cor() - Base correlation matrix
cor_matrix <- cor(mtcars[, c("mpg", "cyl", "hp", "wt", "qsec")])
cat("1. cor() - Correlation Matrix:\n")
print(round(cor_matrix, 2))

# Function 2: corrplot() - Visual correlation plot
cat("2. corrplot() - Generates a visual heatmap (plot output)\n")
# corrplot(cor_matrix, method = "color", type = "upper")  # Uncomment to plot

# Function 3: corrplot.mixed() - Upper and lower panel
cat("3. corrplot.mixed() - Mixed visualization (plot output)\n")
# corrplot.mixed(cor_matrix)  # Uncomment to plot

# Function 4: cor.mtest() - Significance test for correlation
cor_test <- cor.mtest(mtcars[, c("mpg", "cyl", "hp", "wt", "qsec")])
cat("4. cor.mtest() - Significance p-values (top row):\n")
print(round(cor_test$p[1, ], 4))

# Function 5: Finding strongest correlation pair
cat("5. Strongest correlation in mtcars:\n")
cor_full <- cor(mtcars)
diag(cor_full) <- 0  # remove self-correlations
max_idx <- which(abs(cor_full) == max(abs(cor_full)), arr.ind = TRUE)
cat("   Variables:", rownames(max_idx)[1], "&", colnames(cor_full)[max_idx[1, 2]],
    "| r =", round(cor_full[max_idx[1, 1], max_idx[1, 2]], 4), "\n")

cat("\n✅ Data Analytics R - COMPLETE!\n")
