import numpy as np
import gudhi as gd

class TopologicalFeatures:
    def __init__(self, alpha=0.5, diffusion_steps=3):
        self.alpha = alpha
        self.t = diffusion_steps

    def build_graph_laplacian(self, returns_window):
        # --- SAFE MODE (Standard Correlation) ---
        # This prevents the crash on Mac by avoiding LedoitWolf
        corr_matrix = returns_window.corr().values
        
        # Replace NaNs with 0 if any appear
        corr_matrix = np.nan_to_num(corr_matrix)
        
        # Normalize to be safe (ensure diagonals are 1)
        np.fill_diagonal(corr_matrix, 1)
        
        # 2. Construct Weight Matrix W
        # Zero out negative correlations and self-loops
        W = np.maximum(corr_matrix, 0)
        np.fill_diagonal(W, 0)
        
        # 3. Compute Degree Matrix D and Laplacian L
        degree = np.sum(W, axis=1)
        D = np.diag(degree)
        L = D - W
        
        return L, corr_matrix

    def get_local_mispricings(self, current_returns, L):
        # Equation: h = (I - alpha * L)^t * x
        x = current_returns
        N = len(x)
        I = np.eye(N)
        
        step_op = I - (self.alpha * L)
        diffusion_op = np.linalg.matrix_power(step_op, self.t)
        
        h = diffusion_op @ x
        
        # Residual e = x - h
        e = x - h
        return e

    def compute_persistence_features(self, corr_matrix):
        # Metric: d_ij = sqrt(2 * (1 - rho_ij))
        # Clip to ensure valid range [-1, 1]
        corr_clamped = np.clip(corr_matrix, -1, 1)
        dist_matrix = np.sqrt(2 * (1 - corr_clamped))
        
        # Topological Data Analysis (TDA)
        # We wrap this in a try/except block just in case GUDHI fails
        try:
            rips = gd.RipsComplex(distance_matrix=dist_matrix, max_edge_length=2.0)
            simplex_tree = rips.create_simplex_tree(max_dimension=2)
            diag = simplex_tree.persistence()
            
            # Sum of persistence for H0 (clusters) and H1 (loops)
            h0_life = sum(p[1][1] - p[1][0] for p in diag if p[0] == 0 and p[1][1] != float('inf'))
            h1_life = sum(p[1][1] - p[1][0] for p in diag if p[0] == 1)
            
            return np.array([h0_life, h1_life])
        except Exception:
            # Fallback if topology fails
            return np.array([0.0, 0.0])

    def normalize_features(self, features):
        """
        Z-score normalization to make features friendly for Machine Learning.
        """
        mean = np.mean(features, axis=0)
        std = np.std(features, axis=0)
        # Avoid division by zero
        std[std == 0] = 1
        return (features - mean) / std