import numpy as np


class LinearRegression:
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = np.array(x)
        self.y = np.array(y)
        self.__correlation_coefficient = self.__correlation()
        self.__slope = self.__calculate_slope()
        self.__intercept = self.__calculate_intercept()

    def __correlation(self) -> float:
        return float(np.corrcoef(self.x, self.y)[0, 1])

    def __calculate_slope(self) -> float:
        x_mean = np.mean(self.x)
        y_mean = np.mean(self.y)
        numerator = np.sum((self.x - x_mean) * (self.y - y_mean))
        denominator = np.sum((self.x - x_mean) ** 2)
        return float(numerator / denominator)

    def __calculate_intercept(self) -> float:
        return float(np.mean(self.y) - self.__slope * np.mean(self.x))

    def predict(self, x: float | np.ndarray) -> float | np.ndarray:
        return self.__slope * x + self.__intercept

    @property
    def correlation_coefficient(self) -> float:
        return self.__correlation_coefficient

    @property
    def slope(self) -> float:
        return self.__slope

    @property
    def intercept(self) -> float:
        return self.__intercept


