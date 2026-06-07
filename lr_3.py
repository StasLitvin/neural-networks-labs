import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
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

    def get_weights(self):
        return np.concatenate([self.weights_input_hidden.flatten(), self.weights_hidden_output.flatten(),
                               self.bias_hidden.flatten(), self.bias_output.flatten()])

    def set_weights(self, weights):
        self.weights_input_hidden = weights[:self.input_size * self.hidden_size].reshape(self.input_size, self.hidden_size)
        self.weights_hidden_output = weights[self.input_size * self.hidden_size:self.input_size * self.hidden_size + self.hidden_size * self.output_size].reshape(self.hidden_size, self.output_size)
        self.bias_hidden = weights[self.input_size * self.hidden_size + self.hidden_size * self.output_size:self.input_size * self.hidden_size + self.hidden_size * self.output_size + self.hidden_size].reshape(1, self.hidden_size)
        self.bias_output = weights[self.input_size * self.hidden_size + self.hidden_size * self.output_size + self.hidden_size:].reshape(1, self.output_size)

training_inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
labels = np.array([[0], [1], [1], [0]])

def fitness(nn):
    error = 0
    for inputs, label in zip(training_inputs, labels):
        prediction = nn.predict(inputs)
        error += np.sum((label - prediction) ** 2)
    return 1 / (1 + error)

def genetic_algorithm(population_size, generations, mutation_rate):
    population = [NeuralNetwork(2, 4, 1) for _ in range(population_size)]

    for generation in range(generations):
        population = sorted(population, key=lambda x: fitness(x), reverse=True)
        print(f"Generation {generation}: Best fitness = {fitness(population[0])}")

        new_population = []

        elite_count = int(0.1 * population_size)
        new_population.extend(population[:elite_count])

        for _ in range(population_size - elite_count):
            parent1 = np.random.choice(population[:elite_count])
            parent2 = np.random.choice(population[:elite_count])
            child = NeuralNetwork(2, 4, 1)
            child_weights = crossover(parent1.get_weights(), parent2.get_weights())
            child_weights = mutate(child_weights, mutation_rate)
            child.set_weights(child_weights)
            new_population.append(child)

        population = new_population

    return population[0]

def crossover(parent1, parent2):
    crossover_point = np.random.randint(0, len(parent1))
    return np.concatenate((parent1[:crossover_point], parent2[crossover_point:]))

def mutate(weights, mutation_rate):
    for i in range(len(weights)):
        if np.random.rand() < mutation_rate:
            weights[i] += np.random.normal(0, 0.1)
    return weights

best_nn = genetic_algorithm(population_size=20, generations=1000, mutation_rate=0.01)

print("Тестирование нейронной сети для операции XOR:")
for inputs in training_inputs:
    print(f"Вход: {inputs}, Выход: {best_nn.predict(inputs)}")
