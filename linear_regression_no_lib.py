x = [1, 2, 3, 4, 5]
y = [40,50,60,70,80]

mean_x = sum(x) / len(x)
mean_y = sum(y) / len(y)

numerator = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
denominator = sum((xi - mean_x)**2 for xi in x)

m = numerator / denominator
b = mean_y - (m * mean_x)

print(f"Slope (m): {m}")
print(f"Intercept (b): {b}")

new_x = 6
prediction = m * new_x + b
print(f"Prediction for x=6: {prediction}")
