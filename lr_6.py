import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):

        self.weights_input_hidden = np.random.rand(input_size, hidden_size)
        self.weights_hidden_output = np.random.rand(hidden_size, output_size)
        self.bias_hidden = np.random.rand(1, hidden_size)
        self.bias_output = np.random.rand(1, output_size)

    def predict(self, inputs):

        hidden_input = np.dot(inputs, self.weights_input_hidden) + self.bias_hidden
        hidden_output = sigmoid(hidden_input)
        final_input = np.dot(hidden_output, self.weights_hidden_output) + self.bias_output
        final_output = sigmoid(final_input)
        return final_output

    def train(self, training_inputs, labels, learning_rate, epochs):
        for _ in range(epochs):

            hidden_input = np.dot(training_inputs, self.weights_input_hidden) + self.bias_hidden
            hidden_output = sigmoid(hidden_input)
            final_input = np.dot(hidden_output, self.weights_hidden_output) + self.bias_output
            final_output = sigmoid(final_input)

            output_error = labels - final_output
            output_delta = output_error * sigmoid_derivative(final_output)

            hidden_error = output_delta.dot(self.weights_hidden_output.T)
            hidden_delta = hidden_error * sigmoid_derivative(hidden_output)

            self.weights_hidden_output += hidden_output.T.dot(output_delta) * learning_rate
            self.bias_output += np.sum(output_delta, axis=0, keepdims=True) * learning_rate
            self.weights_input_hidden += training_inputs.T.dot(hidden_delta) * learning_rate
            self.bias_hidden += np.sum(hidden_delta, axis=0, keepdims=True) * learning_rate

training_inputs = np.eye(10)

labels = np.array([
    [1, 1, 1, 1, 1, 1, 0],
    [0, 1, 1, 0, 0, 0, 0],
    [1, 1, 0, 1, 1, 0, 1],
    [1, 1, 1, 1, 0, 0, 1],
    [0, 1, 1, 0, 0, 1, 1],
    [1, 0, 1, 1, 0, 1, 1],
    [1, 0, 1, 1, 1, 1, 1],
    [1, 1, 1, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 0, 1, 1]
])

nn_segments = NeuralNetwork(input_size=10, hidden_size=10, output_size=7)
nn_segments.train(training_inputs, labels, learning_rate=0.1, epochs=10000)

training_inputs_reverse = labels
labels_reverse = np.eye(10)

nn_digits = NeuralNetwork(input_size=7, hidden_size=10, output_size=10)
nn_digits.train(training_inputs_reverse, labels_reverse, learning_rate=0.1, epochs=10000)

def visualize_7segment(output):
    segments = [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5],
        [5, 0],
        [0, 3]
    ]

print("Тестирование нейронной сети для 7-сегментного индикатора:")
for i, inputs in enumerate(training_inputs):
    output = nn_segments.predict(inputs)
    print(f"Вход: {inputs}, Выход: {output}")
    visualize_7segment(output)
import matplotlib.pyplot as plt

digit_to_segments = {
    0: [1, 1, 1, 1, 1, 1, 0],
    1: [0, 1, 1, 0, 0, 0, 0],
    2: [1, 1, 0, 1, 1, 0, 1],
    3: [1, 1, 1, 1, 0, 0, 1],
    4: [0, 1, 1, 0, 0, 1, 1],
    5: [1, 0, 1, 1, 0, 1, 1],
    6: [1, 0, 1, 1, 1, 1, 1],
    7: [1, 1, 1, 0, 0, 0, 0],
    8: [1, 1, 1, 1, 1, 1, 1],
    9: [1, 1, 1, 0, 0, 1, 1]
}

segments = [0, 0, 0, 0, 0, 0, 0]
value = None

def update_value():
    global value
    for digit, seg in digit_to_segments.items():
        output = nn_digits.predict(segments)
        predicted_digit = np.argmax(output)
        if seg == segments:
            value = digit
            break
    else:
        output = nn_digits.predict(segments)
        predicted_digit = np.argmax(output)
        value = predicted_digit

def plot_segments():
    plt.clf()
    plt.axis('off')
    plt.title(f"Текущее число: {value if value is not None else 'Невозможно определить'}", fontsize=14)

    segment_coords = [
        [(0.2, 0.8), (0.8, 0.8)],
        [(0.9, 0.7), (0.9, 0.5)],
        [(0.9, 0.3), (0.9, 0.1)],
        [(0.2, 0), (0.8, 0)],
        [(0.1, 0.3), (0.1, 0.1)],
        [(0.1, 0.7), (0.1, 0.5)],
        [(0.2, 0.4), (0.8, 0.4)]
    ]

    for i, (start, end) in enumerate(segment_coords):
        color = 'red' if segments[i] else 'grey'
        plt.plot([start[0], end[0]], [start[1], end[1]], color=color, linewidth=8)

    plt.draw()

def on_click(event):
    global segments

    segment_coords = [
        [(0.2, 0.790), (0.8, 0.810)],
        [(0.890, 0.7), (0.910, 0.5)],
        [(0.890, 0.3), (0.910, 0.1)],
        [(0.2, -0.01), (0.8, 0.01)],
        [(0.09, 0.3), (0.110, 0.1)],
        [(0.09, 0.7), (0.110, 0.5)],
        [(0.2, 0.390), (0.8, 0.410)]
    ]

    if event.xdata is not None and event.ydata is not None:
        for i, (start, end) in enumerate(segment_coords):

            if (start[0] <= event.xdata <= end[0] and
                    min(start[1], end[1]) <= event.ydata <= max(end[1], start[1])):
                segments[i] = 1 - segments[i]
                update_value()
                plot_segments()
                break

plt.figure(figsize=(6, 9))
plot_segments()
plt.gcf().canvas.mpl_connect('button_press_event', on_click)
plt.show()
