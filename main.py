from data import load_nasdaq, add_periodic_noise, add_anomalies
from models import least_squares, sliding_window, extrapolate, abf, abgf
from display import describe, show_regression, show_plot
from optimize import optimize_polynomial_model

MAX_POLYNOMIAL = 6
NOISE_PERIOD = 300
PERCENT_ANOMALIES = 5
SIGMA_ANOMALIES = 4
WINDOW_SIZE = 30
WINDOW_Q = 3
EXTRAPOLATE_PERCENT = 50

def regression(arr):
    n, *_ = optimize_polynomial_model(arr, MAX_POLYNOMIAL)
    n = int(n)
    regression, coeffs = least_squares(arr, n)
    show_regression(coeffs)

    return regression, coeffs


def extraction():
    arr = load_nasdaq()

    trend, _ = regression(arr)

    m, s = describe(arr, trend, "Original data")
    return trend, m, s


def modelling(trend, m, s):
    arr = add_periodic_noise(trend, m, s, NOISE_PERIOD)
    describe(arr, trend, "Model with noise")

    arr = add_anomalies(arr, PERCENT_ANOMALIES, s * SIGMA_ANOMALIES)
    describe(arr, trend, "Model with noise and anomalies")

    return arr

def anomaly_detection(model, trend):
    arr = sliding_window(model, WINDOW_SIZE, WINDOW_Q)
    describe(arr, trend, "Model after removing anomalies")
    return arr


def extrapolation(model):
    trend, coeffs = regression(model)

    extrapolated = extrapolate(model, EXTRAPOLATE_PERCENT, coeffs)
    show_plot(extrapolated, trend, title="Extrapolated values")


def filter(model):
    filtered = abf(model)
    show_plot(model, filtered, title="Alpha beta filter")


    filtered = abgf(model)
    show_plot(model, filtered, title="Alpha beta gamma filter")


def main():
    trend, m, s = extraction()

    model = modelling(trend, m, s)

    model = anomaly_detection(model, trend)

    extrapolation(model)
    filter(model)


if __name__ == "__main__":
    main()

