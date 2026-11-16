import numpy as np


class IntegrationMethod:
    """Holds configuration and logic for a specific stacking method."""

    def __init__(self, name="mean", n_iterations=5, sigma_clip=5):
        self.name = name.lower()
        self.n_iterations = n_iterations
        self.sigma_clip = sigma_clip

    def apply(self, data):
        """Applies the chosen stacking method on the provided data array."""

        if self.name == "mean":
            return np.mean(data, axis=0).astype(np.float64)
        elif self.name == "median":
            return np.median(data, axis=0).astype(np.float64)
        elif self.name == "sigma_gamma_clipping":
            return self._sigma_gamma_clip(data)
        elif self.name in ("weighted_mean", "weighted_mean_average"):
            return self._weighted_average(data)
        else:
            raise ValueError(f"Method '{self.name}' is not supported.")

    def _sigma_gamma_clip(self, data):
        # implementation placeholder
        return data

    def _weighted_average(self, data):
        # implementation placeholder
        return data
