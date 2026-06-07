import numpy as np

data_AND = ((0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 1))
data_OR = ((0, 0, 0), (0, 1, 1), (1, 0, 1), (0, 0, 0))

def one_perseptron(data):
    w = []
    min_error = float("inf")

    for w1 in np.arange(2.5, 3.5, 0.1):
        for w2 in np.arange(2.5, 3.5, 0.1):
            prediction = []
            for x1, x2, y in data:
                w_sum = w1 * x1 + w2 * x2
                if w_sum > 3.3:
                    y_pred = 1
                else:
                    y_pred = 0
                prediction.append(y_pred)

            error = np.sum((np.array([y for _, _, y in data]) - np.array(prediction)) ** 2)
            if error == 0:
                w.append((w1, w2))
            if error < min_error:
                min_error = error
    return w, min_error

def output(w, func_name, min_e):
    print(f'Для функции {func_name} веса будут при ошибке 0:')
    if w:
        for (w1, w2) in w:
            print(f'w1 {round(w1,1)}, w2 {round(w2,1)}')
    else:
        print(f'Минимальная ошибка составила {min_e}')

w, min_e = one_perseptron(data_OR)
output(w, "OR", min_e)

w, min_e = one_perseptron(data_AND)
output(w, "AND", min_e)
