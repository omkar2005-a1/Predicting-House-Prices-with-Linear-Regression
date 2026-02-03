
# 1. Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 2. Load the Given Dataset
df = pd.read_csv(r"C:\Users\Omkar\OneDrive\Desktop\oasis projects\HousingPricePrediction\Housing.csv")

# 3. Initial Data Exploration
print("First 5 rows of the dataset:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values in Dataset:")
print(df.isnull().sum())

# 4. Data Cleaning & Preprocessing
# Convert categorical variables to numerical using One-Hot Encoding
categorical_columns = df.select_dtypes(include=['object']).columns
df = pd.get_dummies(df, columns=categorical_columns, drop_first=True)

# 5. Feature Selection
X = df.drop('price', axis=1)   # Features
y = df['price']                # Target variable

# 6. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# 8. Make Predictions
y_pred = model.predict(X_test)

# 9. Model Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Results:")
print("Mean Squared Error (MSE):", mse)
print("R-squared Score (R²):", r2)

# 10. Visualization: Actual vs Predicted Prices
plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()

# 11. Save Predictions to CSV
results = pd.DataFrame({
    "Actual Price": y_test,
    "Predicted Price": y_pred
})

results.to_csv("House_Price_Predictions.csv", index=False)

print("\n House Price Prediction Project Completed Successfully!")
print(" Output file saved as: House_Price_Predictions.csv")
