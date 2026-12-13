import pandas as pd

df = pd.read_csv("house_price_random_1000_rows.csv")

# eda 
print(df.head())
print(df.shape)
print(df.info())
print(df.describe())
print(df.isnull().sum())
print(df.duplicated().sum())

# data visualization
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(8, 5))

sns.scatterplot(data=df, x="Area_sqft", y="Price")

plt.title("House Area vs Price")
plt.xlabel("Area (sqft)")
plt.ylabel("Price")

plt.show()

# feature selction
X = df.drop("Price", axis=1)
y = df["Price"]

print("X shape:", X.shape)
print("y shape:", y.shape)

print(X.head())
print(y.head())

# Encoding categorical data
X = pd.get_dummies(X, columns=["Location"], drop_first=True, dtype=int)
print(X.head())
print(X.shape)

# 80% data for training and 20% for testing.
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# Create model & train
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

print("Model trained successfully!")

# Make predictions
y_pred = model.predict(X_test)

print("Predictions:")
print(y_pred[:5])

# evaluate model 
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Actual vs Predicted Visualization
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")

plt.show()

# Predict a new house price 
new_house = pd.DataFrame([{
    "Area_sqft": 2000,
    "Bedrooms": 3,
    "Bathrooms": 2,
    "Floors": 2,
    "House_Age": 10,
    "Location": "Urban"
}])

new_house = pd.get_dummies(
    new_house, columns=["Location"], drop_first=True, dtype=int
)

new_house = new_house.reindex(columns=X.columns, fill_value=0)

prediction = model.predict(new_house)

print("Predicted House Price:", prediction[0])