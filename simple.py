
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
dataset = pd.read_csv('canada_per_capita_income.csv')
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, 1].values
from sklearn.linear_model import LinearRegression
regressor = LinearRegression()
regressor.fit(X, y)
y_pred = regressor.predict([[2020]])
print("Predicted income for 2020:", y_pred[0])
plt.scatter(X, y, color='red')
plt.plot(X, regressor.predict(X), color='blue')
plt.title('Year vs Income')
plt.xlabel('Year')
plt.ylabel('Income')
plt.show()