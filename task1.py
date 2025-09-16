# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ------------------------------
# Sample dataset (replace with real CSV later)
# ------------------------------
data = {
    'square_feet': [1500, 1800, 2400, 3000, 3500, 4000, 4500, 5000],
    'bedrooms':    [3, 4, 3, 5, 4, 5, 6, 5],
    'bathrooms':   [2, 2, 3, 4, 3, 4, 5, 4],
    'price':       [300000, 400000, 500000, 600000, 650000, 700000, 850000, 900000]
}
df = pd.DataFrame(data)

# ------------------------------
# Train/Test Split
# ------------------------------
X = df[['square_feet', 'bedrooms', 'bathrooms']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ------------------------------
# Linear Regression Model
# ------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# ------------------------------
# Evaluation
# ------------------------------
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# ------------------------------
# Graphs
# ------------------------------

# 1. Scatter plot: Actual vs Predicted
plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred, color="blue", edgecolor="k")
plt.plot([y.min(), y.max()], [y.min(), y.max()], color="red", linewidth=2)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")
plt.show()

# 2. Residual Plot
residuals = y_test - y_pred
plt.figure(figsize=(6,4))
sns.histplot(residuals, kde=True, color="purple")
plt.xlabel("Residuals (Actual - Predicted)")
plt.title("Residuals Distribution")
plt.show()

# 3. Feature vs Price (square_feet)
plt.figure(figsize=(6,4))
sns.scatterplot(x=df['square_feet'], y=df['price'], hue=df['bedrooms'], palette="viridis", size=df['bathrooms'], sizes=(40,200))
plt.xlabel("Square Feet")
plt.ylabel("Price")
plt.title("Square Feet vs Price (colored by Bedrooms, size by Bathrooms)")
plt.show()
