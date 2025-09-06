from matplotlib import pyplot as plt
from stats import stat_chars

def describe(arr, trend, title):
    """
    Show statistical characteristics and plot data
    :return: median and standard deviation of data
    """
    m, d, s = stat_chars(arr - trend)
    show_stats(m, d, s, title)
    show_plot(arr, trend, title=title)

    return m, s


def show_stats(m, d, s, title="Statistical characteristics"):
    print(f"{title}\n"
          f"Mean M={m:.3f}\n"
          f"Variance D={d:.3f}\n"
          f"SD σ={s:.3f}\n")

def show_regression(coeffs):
    def term_repr(coef, deg):
        if deg > 1:
            return f"{coef:.4f}t^{deg}"
        elif deg == 1:
            return f"{coef:.4f}t"
        else:
            return f"{coef:.4f}"

    print('Regression model:')
    print("y(t) = ", end='')
    print(" + ".join(term_repr(c, d) for c, d in zip(coeffs, range(len(coeffs), -1, -1))), end="\n\n")


def show_plot(*arrs, title="Data plot"):
    """
    Show plot with specified title
    :param arrs: array or arrays to show plot
    :param title: Plot title
    """
    if not arrs:
        return
    plt.clf()
    for arr in arrs:
        plt.plot(arr)
    plt.title(title)
    plt.show()

