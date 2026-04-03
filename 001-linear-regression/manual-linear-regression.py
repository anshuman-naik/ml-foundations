import numpy as np
import matplotlib.pyplot as plt


def generate_data():
    x = np.arange(1, 51)
    y = 3 * x + np.random.randn(50) * 10
    return x, y


def linear_regression(x, y):
    x_bar = np.mean(x)
    y_bar = np.mean(y)

    num = np.sum((x - x_bar) * (y - y_bar))
    den = np.sum((x - x_bar) ** 2)

    m = num / den
    c = y_bar - m * x_bar

    return m, c


def evaluate(x, y, m, c):
    y_pred = m * x + c

    mse = np.mean((y - y_pred) ** 2)

    ss_total = np.sum((y - np.mean(y)) ** 2)
    ss_residual = np.sum((y - y_pred) ** 2)

    r2 = 1 - (ss_residual / ss_total)

    return mse, r2, y_pred


def plot(x, y, m, c):
    new_x = np.linspace(min(x), max(x), 100)
    new_y = m * new_x + c

    plt.figure()
    plt.scatter(x, y, label="Data")
    plt.plot(new_x, new_y, label="Regression Line")

    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Linear Regression")

    plt.legend()
    plt.grid()
    plt.show()


def main():
    x, y = generate_data()

    m, c = linear_regression(x, y)
    print(f"y = {m}x + {c}")

    mse, r2, y_pred = evaluate(x, y, m, c)
    print("MSE:", mse)
    print("R²:", r2)

    nm_m, nm_c = np.polyfit(x, y, 1)
    print("NumPy:", nm_m, nm_c)

    test = 60
    prediction = m * test + c
    print("Prediction for x=60:", prediction)

    plot(x, y, m, c)


if __name__ == "__main__":
    main()
