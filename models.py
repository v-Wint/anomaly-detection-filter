import numpy as np

def least_squares(arr, n):
    """
    Least squares polynomial regression with degree n
    :param arr: input data
    :param n: last degree
    :return: regression model and coefficients
    """
    length = len(arr)

    y = arr.copy()

    x = np.arange(length)

    f = np.vstack([(x ** i).astype(float) for i in range(n+1)][::-1]).T

    ft = f.T
    coefs = np.linalg.inv(ft.dot(f)).dot(ft).dot(y)

    return f.dot(coefs), coefs


def sliding_window(arr, size=30, q=3.):
    """
    Anomaly detection and removal using a sliding window with q*sigma filtering

    The first `size` samples are processed using a robust standard deviation
    estimated from the Median Absolute Deviation (MAD). Subsequent windows
    are processed with an online update of the mean and variance
    (similar to Welford’s algorithm).

    :param arr: input data array
    :param size: sliding window size
    :param q: threshold multiplier (number of standard deviations for anomaly detection)
    :return: a copy of the input array with anomalies replaced
    """
    arr = arr.copy()
    n = len(arr)

    # =========== MAD for first window =============
    window = arr[:size]
    median = np.median(window)
    mad = np.median(np.abs(window - median))
    prev_std = mad * 1.4826

    for i in range(size):
        if abs(window[i] - median) > q * prev_std:
            arr[i] = median

    # ======== next windows remove q sigma ==============
    prev_mean = window.mean()
    M2 = np.sum((window - prev_mean) ** 2)

    for i in range(n - size):
        old = arr[i]
        new = arr[i + size]

        std = np.sqrt(M2 / (size - 1))

        mean = prev_mean + (new - old) / size

        if abs(new - mean) > q * std:
            arr[i + size] = mean
            mean = prev_mean + (mean - old) / size

        M2 = M2 + (arr[i + size] - old) * ((arr[i + size] - mean) + (old - prev_mean))
        prev_mean = mean

    return arr

def populate(x, coeffs):
    """
    Populate regression model on data
    :param x: regressor values - independent variables
    :param coeffs: polynomial regression model coefficients
    :return: populated regression model on x
    """
    return sum([coef * x ** j for j, coef in enumerate(coeffs[::-1])])


def extrapolate(arr, percent, coeffs):
    """
    Extrapolate input array
    :param arr: input array
    :param percent: percentage of input array length for extrapolation
    :param coeffs: polynomial regression coefficients
    :return: extrapolated array
    """
    n = len(arr)
    x = np.arange(n, int(n * (1 + percent / 100)))

    arr = np.append(arr, populate(x, coeffs))

    return arr


def abf(arr):
    """
    Time-varying alpha-beta filtering implementation
    :param arr: input arr
    :return: filtered arr
    """
    n = len(arr)
    filtered = arr.copy()

    pos = arr[0]

    vel = 0

    for i in range(1, n):
        pred = pos + vel
        res = arr[i] - pred

        alpha = 2 * (2 * i - 1) / i / (i + 1)
        beta = 6 / i / (i + 1)

        pos = pred + alpha * res
        vel = vel + beta * res

        filtered[i] = pos

    return filtered


def abgf(arr):
    """
    Time-varying alpha-beta-gamma filtering implementation
    :param arr: input arr
    :return: filtered arr
    """
    n = len(arr)
    filtered = arr.copy()

    pos = arr[0]
    vel = 0
    acc = 0

    for i in range(1, n):
        pred = pos + vel + 0.5 * acc
        res = arr[i] - pred

        alpha = 3 * (3*i**2 - 3*i + 2) / (i * (i + 1) * (i + 2))
        beta  = 18 * (2*i - 1) / (i * (i + 1) * (i + 2))
        gamma = 60 / (i * (i + 1) * (i + 2))

        pos = pred + alpha * res
        vel = vel + beta * res
        acc = acc + gamma * res

        filtered[i] = pos

    return filtered

