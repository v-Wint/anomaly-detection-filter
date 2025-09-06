import numpy as np
import pandas as pd

from models import least_squares, populate
from stats import mean_absolute_error, r2_score


def optimize_polynomial_model(arr, max_n):
    """
    Find the best polynomial degree for regression for given array by MAE score
    :param arr: input array
    :param max_n: max polynomial degree
    :return: degree, mae score, r2 score
    """
    n = len(arr)
    k = int(len(arr) * 0.7)
    train, test = arr[:k], arr[k:]

    results = {
        'n': [],
        'mae': [],
        'r2': [],
    }

    for i in range(1, max_n + 1):
        _, coeffs = least_squares(train, i)
        pred_test = populate(np.arange(k, n), coeffs)

        results['n'] += i,
        results['mae'] += mean_absolute_error(test, pred_test),
        results['r2'] += r2_score(test, pred_test),

    results = pd.DataFrame(results)
    print('Polynomial model optimization results: ', results, sep='\n')

    optimal = results[results.mae == results.mae.min()]
    print('\nOptimal: ', optimal, sep='\n', end='\n\n')
    return optimal.iloc[0].to_list()


