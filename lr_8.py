import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import MinMaxScaler

class SOM:
    def __init__(self, input_size, map_size):
        self.input_size = input_size
        self.map_size = map_size
        self.weights = np.random.rand(map_size[0], map_size[1], input_size)

    def train(self, data, num_epochs, learning_rate):
        for epoch in range(num_epochs):
            for x in data:

                bmu_idx = self.find_bmu(x)

                self.update_weights(x, bmu_idx, learning_rate, epoch, num_epochs)

            learning_rate *= 0.95

    def find_bmu(self, x):
        distances = np.linalg.norm(self.weights - x, axis=2)
        return np.unravel_index(np.argmin(distances), distances.shape)

    def update_weights(self, x, bmu_idx, learning_rate, epoch, num_epochs):
        for i in range(self.map_size[0]):
            for j in range(self.map_size[1]):
                dist = np.linalg.norm([i - bmu_idx[0], j - bmu_idx[1]])

                radius = self.map_size[0] * np.exp(-epoch / (num_epochs / 2))
                if dist <= radius:
                    influence = np.exp(-dist ** 2 / (2 * (radius ** 2)))
                    self.weights[i, j] += learning_rate * influence * (x - self.weights[i, j])

    def get_clusters(self, data):
        clusters = []
        for x in data:
            bmu_idx = self.find_bmu(x)
            clusters.append(bmu_idx)
        return np.array(clusters)

iris = load_iris()
data = iris.data
labels = iris.target

scaler = MinMaxScaler()
data = scaler.fit_transform(data)

som = SOM(input_size=4, map_size=(2, 2))
som.train(data, num_epochs=100, learning_rate=0.1)

clusters = som.get_clusters(data)

plt.figure(figsize=(10, 10))

colors = ['red', 'green', 'blue', 'orange']

cluster_data = {0: [], 1: [], 2: [], 3: []}
for i, cluster in enumerate(clusters):
    cluster_data[cluster[0] * 2 + cluster[1]].append(data[i])

for i in range(4):
    cluster_points = np.array(cluster_data[i])
    plt.scatter(cluster_points[:, 0], cluster_points[:, 1], color=colors[i], label=f'Кластер {i+1}')

plt.title('Карта Кохонена с кластерами (2x2)')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.show()
