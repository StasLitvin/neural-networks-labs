import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_curve, auc
import matplotlib.pyplot as plt

data = yf.download('^RTS', start='2013-01-01', end='2023-01-01')

data = data.dropna()

data['SMA_50'] = data['Close'].rolling(window=50).mean()
data['RSI'] = 100 - (100 / (1 + (data['Close'].diff() / data['Close'].shift())))
data['MACD'] = data['Close'].ewm(span=12).mean() - data['Close'].ewm(span=26).mean()

data = data.dropna()

X = data[['SMA_50', 'RSI', 'MACD']]
y = np.where(data['Close'].shift(-1) > data['Close'], 1, 0)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=150, random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print('Accuracy:', accuracy_score(y_test, y_pred))
print('Classification Report:')
print(classification_report(y_test, y_pred))

fpr, tpr, _ = roc_curve(y_test, y_pred)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc="lower right")
plt.show()

X_last = data[['SMA_50', 'RSI', 'MACD']].tail(30)
y_last_pred = model.predict(X_last)

print('Прогноз разворота тренда на последние 30 дней:')
print(y_last_pred)

plt.figure(figsize=(10, 6))
plt.plot(data.index[-30:], data['Close'].tail(30), label='Фактическая цена закрытия')

pred_index = data.index[-30:]

max_close = data['Close'].tail(30).max()[0]
pred_values = y_last_pred * max_close

plt.plot(pred_index, pred_values, 'ro', label='Прогноз разворота тренда')
plt.xlabel('Дата')
plt.ylabel('Цена закрытия')
plt.title('Прогноз разворота тренда индекса РТС')
plt.legend()
plt.show()
