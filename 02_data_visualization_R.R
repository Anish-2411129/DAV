# ============================================================
# DATA VISUALIZATION LIBRARY IN R
# Using 5 Libraries, 5 Functions Each
# All examples use built-in datasets
# ============================================================

# Install required packages (run once):
# install.packages(c("ggplot2", "lattice", "plotly", "ggpubr", "corrplot"))

library(ggplot2)
library(lattice)
library(plotly)
library(ggpubr)
library(corrplot)

cat("============================================================\n")
cat("  DATA VISUALIZATION LIBRARY IN R\n")
cat("============================================================\n")

# Load built-in datasets
data(iris)
data(mtcars)
data(airquality)
data(economics, package = "ggplot2")


# ============================================================
# 1. ggplot2 - Grammar of Graphics
# ============================================================
cat("\n--- 1. ggplot2 (Grammar of Graphics) ---\n")

# Function 1: geom_point() - Scatter plot
p1 <- ggplot(iris, aes(x = Sepal.Length, y = Petal.Length, color = Species)) +
  geom_point(size = 2, alpha = 0.7) +
  ggtitle("1. Scatter Plot (geom_point) - Iris") +
  theme_minimal()
print(p1)
cat("1. geom_point() - Scatter plot created\n")

# Function 2: geom_bar() - Bar chart
mtcars$cyl_f <- factor(mtcars$cyl)
p2 <- ggplot(mtcars, aes(x = cyl_f, fill = cyl_f)) +
  geom_bar() +
  ggtitle("2. Bar Chart (geom_bar) - Cars by Cylinders") +
  xlab("Cylinders") + ylab("Count") +
  theme_minimal()
print(p2)
cat("2. geom_bar() - Bar chart created\n")

# Function 3: geom_histogram() - Histogram
p3 <- ggplot(iris, aes(x = Sepal.Width, fill = Species)) +
  geom_histogram(bins = 20, alpha = 0.6, position = "identity") +
  ggtitle("3. Histogram (geom_histogram) - Sepal Width") +
  theme_minimal()
print(p3)
cat("3. geom_histogram() - Histogram created\n")

# Function 4: geom_boxplot() - Box plot
p4 <- ggplot(iris, aes(x = Species, y = Petal.Width, fill = Species)) +
  geom_boxplot() +
  ggtitle("4. Box Plot (geom_boxplot) - Petal Width by Species") +
  theme_minimal()
print(p4)
cat("4. geom_boxplot() - Box plot created\n")

# Function 5: geom_line() - Line chart
airquality$Month_f <- factor(airquality$Month)
monthly_temp <- aggregate(Temp ~ Month, data = airquality, FUN = mean)
p5 <- ggplot(monthly_temp, aes(x = Month, y = Temp)) +
  geom_line(color = "steelblue", linewidth = 1.2) +
  geom_point(color = "red", size = 3) +
  ggtitle("5. Line Chart (geom_line) - Avg Temp by Month") +
  theme_minimal()
print(p5)
cat("5. geom_line() - Line chart created\n")


# ============================================================
# 2. lattice - Trellis / Conditioning Plots
# ============================================================
cat("\n--- 2. lattice (Trellis Graphics) ---\n")

# Function 1: xyplot() - Scatter plot with conditioning
p_lat1 <- xyplot(Petal.Length ~ Sepal.Length | Species,
                 data = iris,
                 main = "1. xyplot() - Iris by Species",
                 pch = 19, col = "steelblue")
print(p_lat1)
cat("1. xyplot() - Conditioned scatter plot created\n")

# Function 2: barchart() - Bar chart
avg_mpg <- tapply(mtcars$mpg, mtcars$cyl, mean)
bardata <- data.frame(cyl = names(avg_mpg), mpg = as.numeric(avg_mpg))
p_lat2 <- barchart(mpg ~ cyl, data = bardata,
                   main = "2. barchart() - Avg MPG by Cylinders",
                   col = "lightblue")
print(p_lat2)
cat("2. barchart() - Bar chart created\n")

# Function 3: histogram() - Histogram
p_lat3 <- histogram(~ Sepal.Length | Species,
                    data = iris,
                    main = "3. histogram() - Sepal Length by Species",
                    col = "salmon")
print(p_lat3)
cat("3. histogram() - Histogram by group created\n")

# Function 4: bwplot() - Box and Whisker plot
p_lat4 <- bwplot(Species ~ Sepal.Width,
                 data = iris,
                 main = "4. bwplot() - Sepal Width by Species",
                 col = "lightgreen")
print(p_lat4)
cat("4. bwplot() - Box & Whisker plot created\n")

# Function 5: densityplot() - Density plot
p_lat5 <- densityplot(~ Petal.Length,
                      groups = Species,
                      data = iris,
                      main = "5. densityplot() - Petal Length Density",
                      auto.key = list(space = "right"))
print(p_lat5)
cat("5. densityplot() - Density plot created\n")


# ============================================================
# 3. plotly (R version) - Interactive Plots
# ============================================================
cat("\n--- 3. plotly (Interactive Visualization) ---\n")

# Function 1: plot_ly() scatter
fig1 <- plot_ly(data = iris,
                x = ~Sepal.Length, y = ~Petal.Length,
                color = ~Species, type = 'scatter', mode = 'markers') %>%
  layout(title = "1. plot_ly() - Interactive Scatter")
print(fig1)
cat("1. plot_ly() - Interactive scatter created\n")

# Function 2: add_bars() - Bar chart
cyl_counts <- as.data.frame(table(mtcars$cyl))
fig2 <- plot_ly(data = cyl_counts, x = ~Var1, y = ~Freq, type = 'bar') %>%
  layout(title = "2. add_bars() - Cars by Cylinders")
print(fig2)
cat("2. add_bars() - Interactive bar chart created\n")

# Function 3: add_histogram() - Histogram
fig3 <- plot_ly(data = iris, x = ~Sepal.Width, color = ~Species,
                type = 'histogram', opacity = 0.7) %>%
  layout(title = "3. add_histogram() - Sepal Width")
print(fig3)
cat("3. add_histogram() - Interactive histogram created\n")

# Function 4: add_boxplot() - Box plot
fig4 <- plot_ly(data = iris, y = ~Petal.Width, color = ~Species, type = 'box') %>%
  layout(title = "4. add_boxplot() - Petal Width by Species")
print(fig4)
cat("4. add_boxplot() - Interactive box plot created\n")

# Function 5: add_lines() - Line chart
fig5 <- plot_ly(data = economics, x = ~date, y = ~unemploy, type = 'scatter',
                mode = 'lines', line = list(color = 'orange')) %>%
  layout(title = "5. add_lines() - US Unemployment Over Time")
print(fig5)
cat("5. add_lines() - Interactive line chart created\n")


# ============================================================
# 4. ggpubr - Publication-Ready ggplot2 Charts
# ============================================================
cat("\n--- 4. ggpubr (Publication-Ready Charts) ---\n")

# Function 1: ggscatter() - Scatter with correlation
p_pub1 <- ggscatter(iris,
                    x = "Sepal.Length", y = "Petal.Length",
                    color = "Species",
                    add = "reg.line",
                    cor.coef = TRUE,
                    title = "1. ggscatter() - With Regression & Correlation")
print(p_pub1)
cat("1. ggscatter() - Scatter with statistics created\n")

# Function 2: ggboxplot() - Box plot
p_pub2 <- ggboxplot(iris, x = "Species", y = "Sepal.Width",
                    fill = "Species",
                    palette = "jco",
                    title = "2. ggboxplot() - Sepal Width by Species")
print(p_pub2)
cat("2. ggboxplot() - Publication box plot created\n")

# Function 3: ggbarplot() - Bar chart with error bars
p_pub3 <- ggbarplot(iris, x = "Species", y = "Petal.Length",
                    fill = "Species",
                    add = "mean_se",
                    palette = "npg",
                    title = "3. ggbarplot() - Mean Petal Length ± SE")
print(p_pub3)
cat("3. ggbarplot() - Bar with error bars created\n")

# Function 4: gghistogram() - Histogram with density
p_pub4 <- gghistogram(iris, x = "Sepal.Length",
                      fill = "Species",
                      add = "mean", rug = TRUE,
                      title = "4. gghistogram() - Sepal Length Distribution")
print(p_pub4)
cat("4. gghistogram() - Histogram with density created\n")

# Function 5: ggarrange() - Arrange multiple plots
p_a <- ggboxplot(iris, x = "Species", y = "Sepal.Length", fill = "Species")
p_b <- ggboxplot(iris, x = "Species", y = "Petal.Length", fill = "Species")
p_pub5 <- ggarrange(p_a, p_b, ncol = 2, common.legend = TRUE, legend = "bottom",
                    labels = c("Sepal", "Petal")) 
print(p_pub5)
cat("5. ggarrange() - Multi-panel figure created\n")


# ============================================================
# 5. corrplot - Correlation Visualization
# ============================================================
cat("\n--- 5. corrplot (Correlation Visualization) ---\n")

# Compute correlation matrix
cor_mat <- cor(iris[, 1:4])

# Function 1: corrplot() - Basic correlation heatmap
corrplot(cor_mat, method = "color",
         title = "1. corrplot() - Color Heatmap",
         mar = c(0, 0, 1, 0))
cat("1. corrplot() - Basic heatmap created\n")

# Function 2: corrplot() with circles
corrplot(cor_mat, method = "circle",
         title = "2. corrplot() - Circle Method",
         mar = c(0, 0, 1, 0))
cat("2. corrplot() circle - Circles by correlation strength\n")

# Function 3: corrplot.mixed() - Numbers + colors
corrplot.mixed(cor_mat,
               lower = "number", upper = "color",
               title = "3. corrplot.mixed() - Numbers + Colors")
cat("3. corrplot.mixed() - Mixed display created\n")

# Function 4: corrplot() with significance marks
sig_test <- cor.mtest(iris[, 1:4])
corrplot(cor_mat, p.mat = sig_test$p, sig.level = 0.05,
         insig = "blank",
         title = "4. corrplot() - With Significance",
         mar = c(0, 0, 1, 0))
cat("4. corrplot() - Significance marked (blanks = not significant)\n")

# Function 5: corrplot() with hierarchical clustering
corrplot(cor_mat, order = "hclust", addrect = 2,
         method = "color", tl.col = "black",
         title = "5. corrplot() - Hierarchical Clustering",
         mar = c(0, 0, 1, 0))
cat("5. corrplot() - Clustered correlation plot created\n")

cat("\n✅ Data Visualization R - COMPLETE!\n")
cat("   All plots generated as graphical output windows\n")
