import matplotlib.pyplot as plt
import numpy as np

def draw_hexagon(center, radius, color, ax):
    """
    Рисует правильный шестиугольник с заданным центром, радиусом и цветом.
    """
    angles = np.linspace(0, 2 * np.pi, 7)
    x = center[0] + radius * np.cos(angles)
    y = center[1] + radius * np.sin(angles)

    ax.plot(x, y, color=color, linewidth=2)

def main():

    fig, ax = plt.subplots()

    center = (0, 0)
    radius = 1
    color = 'blue'

    draw_hexagon(center, radius, color, ax)

    ax.set_aspect('equal')
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_xticks([])
    ax.set_yticks([])

    plt.show()

if __name__ == "__main__":
    main()
