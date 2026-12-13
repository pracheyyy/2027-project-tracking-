import numpy as np
from sklearn.linear_model import LinearRegression

X = np.array([
    [500, 1, 2],
    [800, 2, 3],
    [1000, 2, 4],
    [1500, 3, 5],
    [2000, 4, 5]
])

y = np.array([25, 40, 50, 75, 100])

model = LinearRegression()

model.fit(X, y)

prediction = model.predict([[1200, 3, 4]])

print(prediction)