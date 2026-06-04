import numpy as np


def generate_population(pop_size, rows, cols, ones_per_row, seed=None):
    """
    Generate a population of random binary matrices.

    Parameters
    ----------
    pop_size : int
        Number of individuals in the population.
    rows : int
        Number of rows per matrix.
    cols : int
        Number of columns.
    ones_per_row : int
        Number of ones in each row (must be <= cols).
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray of shape (pop_size, rows, cols) and dtype uint8 (0/1).
    """
    if seed is not None:
        np.random.seed(seed)

    # Initialize array of zeros
    population = np.zeros((pop_size, rows, cols), dtype=np.uint8)

    # For each individual and each row
    for i in range(pop_size):
        for r in range(rows):
            # Randomly select ones_per_row unique columns
            cols_indices = np.random.choice(cols, ones_per_row, replace=False)
            population[i, r, cols_indices] = 1
    return population


# Usage example:
if __name__ == "__main__":
    pop = generate_population(
        pop_size=5, rows=4, cols=10, ones_per_row=3, seed=42
    )
    print("Population shape:", pop.shape)                 # (5, 4, 10)
    print("Row sums for first individual:\n", pop[0].sum(axis=1))  # [3 3 3 3]
