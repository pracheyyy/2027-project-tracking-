import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression

x = np.array([[1], [2], [3], [4], [5],[7],[8]])
y = np.array([20, 30, 40, 50, 60, 100, 120])

model = LinearRegression()
model.fit(x,y)

print(model.coef_[0])
print(model.intercept_)

print("prediction for 6")
prediction = model.predict([[6]])
print(prediction[0])

# ---------------------------------------------- 
plt.scatter(x,y,label="actual data")
plt.plot(x,model.predict(x),label="regression line")

plt.xlabel("study hours")
plt.ylabel("marks")
plt.title("linear regression")

plt.legend()
plt.show()

# ----------------------------------------------