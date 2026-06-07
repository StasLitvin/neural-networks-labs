import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error, explained_variance_score

dates = pd.date_range(start='2010-01-30', end='2024-10-31', freq='ME')

print(dates)
data = []
with open("pd2.txt", "r") as file:
    for line in file:
        break
    for line in file:
        b = [float(x) for x in line.split()]
        for i in range(1, 13):
            try:
                data.append(b[i])
            except IndexError:
                print(line)
print(data)

temperature = data

temperature_df = pd.DataFrame({'Дата': dates, 'Температура': temperature})

temperature_df.set_index('Дата', inplace=True)

train_size = int(len(temperature_df) * 0.8)
train_data = temperature_df[:train_size]
test_data = temperature_df[train_size:]

plt.figure(figsize=(12, 6))
plt.plot(train_data.index, train_data['Температура'], label='Обучающая выборка', color='blue')
plt.plot(test_data.index, test_data['Температура'], label='Тестовая выборка', color='orange')
plt.title('Средняя месячная температура')
plt.xlabel('Дата')
plt.ylabel('Температура (°C)')
plt.legend()
plt.grid(True)
plt.show()

model = SARIMAX(train_data['Температура'], order=(1, 1, 1), seasonal_order=(1, 1, 1, 12))
model_fit = model.fit()

print(model_fit.summary())

forecast = model_fit.get_forecast(steps=len(test_data))

mse = mean_squared_error(test_data['Температура'], forecast.predicted_mean)
mae = mean_absolute_error(test_data['Температура'], forecast.predicted_mean)
r = explained_variance_score(test_data['Температура'], forecast.predicted_mean)

print(f'MSE: {mse}')
print(f'MAE: {mae}')
print(f'r^2: {r}')

plt.figure(figsize=(12, 6))
plt.plot(train_data.index, train_data['Температура'], label='Обучающая выборка', color='blue')
plt.plot(test_data.index, test_data['Температура'], label='Тестовая выборка', color='orange')
plt.plot(test_data.index, forecast.predicted_mean, label='Прогноз на тестовой выборке', color='green')
plt.title('Прогноз средней месячной температуры')
plt.xlabel('Дата')
plt.ylabel('Температура (°C)')
plt.legend()
plt.grid(True)
plt.show()
