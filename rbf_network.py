import numpy as np
from sklearn.metrics import mean_absolute_error

class RBFNetwork:
    def __init__(self, n_centers=None, error_optimo=0.10, init_method='random'):
        self.n_centers = n_centers
        self.error_optimo = error_optimo
        self.init_method = init_method
        self.centers = None
        self.weights = None

    def _initialize_centers(self, X):
        if self.init_method == 'kmeans':
            from sklearn.cluster import KMeans
            kmeans = KMeans(n_clusters=self.n_centers, random_state=42, n_init=10)
            kmeans.fit(X)
            self.centers = kmeans.cluster_centers_
        else:
            min_vals = np.min(X, axis=0)
            max_vals = np.max(X, axis=0)
            self.centers = np.random.uniform(min_vals, max_vals, size=(self.n_centers, X.shape[1]))

    def _activation(self, omega):
        return np.where(omega == 0, 0, (omega**2) * np.log(omega))

    def _build_matrix_A(self, X):
        n_samples = X.shape[0]
        distances = np.linalg.norm(X[:, np.newaxis] - self.centers, axis=2)
        activated = self._activation(distances)
        bias = np.ones((n_samples, 1))
        A = np.hstack([bias, activated])
        return A

    def fit(self, X, y):
        if self.centers is None:
            self._initialize_centers(X)
        A = self._build_matrix_A(X)
        self.weights, _, _, _ = np.linalg.lstsq(A, y, rcond=None)

    def predict(self, X):
        A = self._build_matrix_A(X)
        return A @ self.weights

    def get_general_error(self, X, y):
        predictions = self.predict(X)
        return mean_absolute_error(y, predictions)
