import requests
from bs4 import BeautifulSoup
import numpy as np

def load_nasdaq():
    """Load dow jones weekly prices"""

    url = "https://www.fedprimerate.com/dow-jones-industrial-average-history-djia.htm"

    r = requests.get(url)

    r.raise_for_status()

    soup = BeautifulSoup(r.text, "html.parser")

    table = soup.find_all('table')[3]

    prices = []

    for row in table.find_all('tr')[118:-18]:
        td = row.find_all('td')
        if len(td) > 1:
            prices += float(td[1].text.strip().replace(',', '')),

    return np.array(prices)


def add_normal_noise(arr, m, s):
    return arr + np.random.normal(m, s, len(arr))


def add_periodic_noise(arr, m, s, period):
    n = len(arr)
    t = np.arange(n)

    noise_period = 1 + 0.5 * np.sin(2 * np.pi * t / period)

    noise = np.random.normal(0, 1, n) * noise_period

    noise_scaled = noise / np.std(noise) * s

    noise_scaled = noise_scaled - np.mean(noise_scaled) + m

    return arr + noise_scaled


def add_anomalies(arr, percent, s):
    arr = arr.copy()
    n = len(arr)

    anomalies_n = int(percent * n / 100)

    indices = np.random.randint(0, n, anomalies_n)

    values = np.random.normal(0, s, anomalies_n)

    arr[indices] += values

    return arr

