import numpy as np


def stat_chars(arr):
    m = float(np.median(arr))
    d = float(np.var(arr, ddof=1))
    s = np.sqrt(d)
    return m, d, s


def mean_absolute_error(true, pred):
    """
    Calculate mean absolute error
    :param true: true data
    :param pred: predicted data
    :return: mean absolute error value
    """
    return np.absolute(np.subtract(pred, true)).mean()


def r2_score(true, pred):
    """
    Calculate r2 score
    :param true: true data
    :param pred: predicted data
    :return: r2 score value
    """
    return 1 - (np.subtract(pred, true) ** 2).sum() / (np.subtract(true, true.mean()) ** 2).sum()

