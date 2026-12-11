import numpy as np

def poly_term_derivative(c: float, x: float, n: float) -> float:
    return n * c * np.power(x, n-1)