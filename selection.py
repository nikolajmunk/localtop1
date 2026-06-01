import abc
import numpy as np
from typing import *

UtilityFunction : TypeAlias = Callable[[Any], float]

class SelectionMechanism(abc.ABC):
    @abc.abstractmethod
    def select(self, innerproducts : np.ndarray) -> np.ndarray:
        ...

class Argmax(SelectionMechanism):
    @staticmethod
    def select(innerproducts):
        return np.argmax(innerproducts, axis=-1)

class ExpMech(SelectionMechanism):
    def __init__(self, eps, utility_function : UtilityFunction, sensitivity = 2):
        self.eps = eps
        self.utility_function = utility_function
        self.sensitivity = sensitivity

    def select(self, innerproducts):
        """
        Vectorized exponential-mechanism selection.

        innerproducts can be shape (m,) for one layer or (tau, m) for many layers.
        Returns either one index (scalar) or one index per layer (shape (tau,)).
        """
        innerproducts = np.asarray(innerproducts)
        noise_scale = self.sensitivity / self.eps
        scores = self.utility_function(innerproducts)
        noisy_scores = scores + np.random.gumbel(0, noise_scale, size=scores.shape)
        return np.argmax(noisy_scores, axis=-1)
