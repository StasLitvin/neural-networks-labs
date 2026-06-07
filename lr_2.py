import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

class Perceptron:
    def __init__(self, input_size):
        self.input_size = input_size
        self.weights = np.random.rand(input_size + 1)

    def predict(self, inputs):

        inputs = np.append(inputs, 1)

        weighted_sum = np.dot(inputs, self.weights)

        return sigmoid(weighted_sum)

    def train(self, training_inputs, labels, learning_rate, epochs):
        for epoch in range(epochs):
            total_error = 0
            for inputs, label in zip(training_inputs, labels):

                prediction = self.predict(inputs)

                error = label - prediction

                total_error += error ** 2

                delta = error * sigmoid_derivative(prediction)

                inputs = np.append(inputs, 1)
                self.weights += learning_rate * delta * inputs

            print(f"Эпоха {epoch + 1}/{epochs}, SSE: {total_error}")

training_inputs_and = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
labels_and = np.array([[0], [0], [0], [1]])

training_inputs_or = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
labels_or = np.array([[0], [1], [1], [1]])

perceptron_and = Perceptron(input_size=2)
perceptron_and.train(training_inputs_and, labels_and, learning_rate=0.1, epochs=10000)

perceptron_or = Perceptron(input_size=2)
perceptron_or.train(training_inputs_or, labels_or, learning_rate=0.1, epochs=10000)

print("Тестирование персептрона для операции AND:")
for inputs in training_inputs_and:
    print(f"Вход: {inputs}, Выход: {perceptron_and.predict(inputs)}")

print("\nТестирование персептрона для операции OR:")
for inputs in training_inputs_or:
    print(f"Вход: {inputs}, Выход: {perceptron_or.predict(inputs)}")
