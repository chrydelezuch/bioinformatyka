"""
Genetic Algorithm for Multiple Sequence Alignment (MSA)
using binary encoding and BLOSUM62 scoring.

Amino acid sequences are read from a file.
Format:
    <number_of_sequences>
    <sequence_1>
    <sequence_2>
    ...
"""

try:
    import cupy as np
    CUPY_AVAILABLE = True
except ImportError:
    import numpy as np
    CUPY_AVAILABLE = False

from blosum62 import blosum62 as blosum62_cpu, AA_TO_IDX, AMINO_ACIDS
from crossover import crossover_repair
# generate_population_variable is defined below (variable row sums)
from encoding import decode_alignment, seqs_to_indices, indices_to_seqs


# Upload BLOSUM62 to GPU if CuPy is available
if CUPY_AVAILABLE:
    blosum62 = np.asarray(blosum62_cpu)
else:
    blosum62 = blosum62_cpu


# ──────────────────────────────────────────────
# 1. Reading sequences
# ──────────────────────────────────────────────

def read_sequences(filepath):
    """
    Reads sequences from a file.

    Expected format:
        <N>                 # number of sequences
        <seq_1>
        <seq_2>
        ...

    Returns list of strings (one per sequence).
    """
    with open(filepath, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]

    if not lines:
        raise ValueError("Empty file")

    N = int(lines[0])
    sequences = lines[1:1 + N]

    if len(sequences) != N:
        raise ValueError(f"Expected {N} sequences, found {len(sequences)}")

    # Validate: only standard amino acid characters + maybe '-'
    valid_chars = set(AMINO_ACIDS) - {'-'}
    for seq in sequences:
        for ch in seq.upper():
            if ch not in valid_chars:
                raise ValueError(f"Invalid amino acid '{ch}' in sequence '{seq}'")

    return [seq.upper() for seq in sequences]


# ──────────────────────────────────────────────
# 2. Fitness function (Sum-of-Pairs with BLOSUM62)
# ──────────────────────────────────────────────

def fitness(population, sequences):
    """
    Compute SP (Sum-of-Pairs) fitness for every individual in the population.

    Parameters
    ----------
    population : np.ndarray (pop_size, N, L) of uint8
        Binary-encoded individuals.
    sequences : list of int
        Original sequences (without gaps)

    Returns
    -------
    np.ndarray (pop_size,) of float
        Fitness scores (higher is better).
    """
    scores = np.zeros(population.shape[0], dtype=np.float64)
    
    for idx in range(population.shape[0]):
        p = decode_alignment(population[idx], sequences)
        total = 0.0
        for i in range(p.shape[0]):
            for j in range(i + 1, p.shape[0]):  # tylko i < j
                # Suma blosum dla wszystkich pozycji
                s = np.sum(blosum62[p[i], p[j]])
                total += s
        scores[idx] = total


    
    return scores


# ──────────────────────────────────────────────
# 3. Tournament selection
# ──────────────────────────────────────────────

def tournament_selection(population, scores, tournament_size=3):
    """
    Perform tournament selection.

    Parameters
    ----------
    population : np.ndarray (pop_size, N, L)
    scores : np.ndarray (pop_size,)
    tournament_size : int

    Returns
    -------
    np.ndarray (pop_size, N, L) — selected parents
    """
    pop_size = population.shape[0]
    selected = np.empty_like(population)

    for i in range(pop_size):
        # Pick tournament_size random individuals
        candidates = np.random.choice(pop_size, tournament_size, replace=False)
        winner = candidates[np.argmax(scores[candidates])]
        selected[i] = population[winner]

    return selected


# ──────────────────────────────────────────────
# 4. Mutation (swap 1↔0 preserving row sums)
# ──────────────────────────────────────────────

def mutate(individual, seq_lengths, mutation_rate=0.1):
    """
    Mutate an individual by swapping 1↔0 within each row,
    preserving the number of ones per row.

    Parameters
    ----------
    individual : np.ndarray (N, L) of uint8
    seq_lengths : list of int
        Target number of ones for each row.
    mutation_rate : float
        Probability per row that a swap occurs.

    Returns
    -------
    np.ndarray (N, L) — mutated individual
    """
    N, L = individual.shape
    mutated = individual.copy()

    for row in range(N):
        if np.random.random() < mutation_rate:
            # Find current ones and zeros positions
            ones_pos = np.where(mutated[row] == 1)[0]
            zeros_pos = np.where(mutated[row] == 0)[0]

            if len(ones_pos) == 0 or len(zeros_pos) == 0:
                continue

            # Swap one random 1 with one random 0
            swap_one = np.random.choice(ones_pos)
            swap_zero = np.random.choice(zeros_pos)
            mutated[row, swap_one] = 0
            mutated[row, swap_zero] = 1

    return mutated


# ──────────────────────────────────────────────
# 5. Population generation (variable row sums)
# ──────────────────────────────────────────────

def generate_population_variable(pop_size, seq_lengths, L, seed=None):
    """
    Generate a population of binary matrices where each row i
    has exactly seq_lengths[i] ones.

    Parameters
    ----------
    pop_size : int
    seq_lengths : list of int
        Number of ones per row.
    L : int
        Number of columns.
    seed : int or None

    Returns
    -------
    np.ndarray (pop_size, N, L) of uint8
    """
    if seed is not None:
        np.random.seed(seed)

    N = len(seq_lengths)
    population = np.zeros((pop_size, N, L), dtype=np.uint8)

    for indiv_idx in range(pop_size):
        for row in range(N):
            ones_per_row = seq_lengths[row]
            cols_indices = np.random.choice(L, ones_per_row, replace=False)
            population[indiv_idx, row, cols_indices] = 1

    return population


# ──────────────────────────────────────────────
# 6. Genetic Algorithm Main Loop
# ──────────────────────────────────────────────

def genetic_algorithm(
    sequences,
    pop_size=50,
    generations=100,
    crossover_prob=0.8,
    mutation_rate=0.1,
    tournament_size=3,
    elitism=2,
    seed=None,
    verbose=True
):
    """
    Run the genetic algorithm for MSA.

    Parameters
    ----------
    sequences : list of str
        Input amino acid sequences.
    pop_size : int
        Population size.
    generations : int
        Number of generations.
    crossover_prob : float
        Probability of crossover (0 to 1).
    mutation_rate : float
        Probability of mutation per row.
    tournament_size : int
        Tournament selection size.
    elitism : int
        Number of best individuals to carry over unchanged.
    seed : int or None
        Random seed for reproducibility.
    verbose : bool
        Print progress.

    Returns
    -------
    best_individual : np.ndarray (N, L)
    best_fitness : float
    """
    if seed is not None:
        np.random.seed(seed)

    seq_int = seqs_to_indices(sequences)

    N = len(sequences)
    seq_lengths = [len(s) for s in sequences]
    L = max(seq_lengths)  # allow enough room for gaps

    if verbose:
        print(f"Sequences: {N}")
        for i, s in enumerate(sequences):
            print(f"  [{i}] len={len(s):3d}  {s}")
        print(f"Population size: {pop_size}")
        print(f"Generations: {generations}")
        print()

    # Generate initial population
    population = generate_population_variable(pop_size, seq_lengths, L, seed=seed)

    best_overall_fitness = -np.inf
    best_overall_individual = None

    for gen in range(generations):
        # Evaluate fitness
        scores = fitness(population, seq_int)

        # Track best
        best_idx = np.argmax(scores)
        best_fit = scores[best_idx]

        if best_fit > best_overall_fitness:
            best_overall_fitness = best_fit
            best_overall_individual = population[best_idx].copy()

        if verbose:
            avg_fit = np.mean(scores)
            print(f"Gen {gen:4d} | best={best_fit:8.1f} avg={avg_fit:8.1f}")

        # Elitism: keep the best individuals
        elite_indices = np.argsort(scores)[-elitism:][::-1]
        elites = population[elite_indices].copy()

        # Selection
        parents = tournament_selection(population, scores, tournament_size)

        # Crossover (crossover_repair returns a single child; generate two)
        next_population = np.empty_like(population)
        i = 0
        while i < pop_size:
            if i + 1 < pop_size and np.random.random() < crossover_prob:
                child1 = crossover_repair(parents[i], parents[i + 1])
                child2 = crossover_repair(parents[i], parents[i + 1])
                next_population[i] = child1
                next_population[i + 1] = child2
                i += 2
            else:
                next_population[i] = parents[i].copy()
                if i + 1 < pop_size:
                    next_population[i + 1] = parents[i + 1].copy()
                i += 2

        # Mutation
        for i in range(pop_size):
            next_population[i] = mutate(next_population[i], seq_lengths, mutation_rate)

        # Replace elites (keep best individuals)
        for j, elite_idx in enumerate(range(elitism)):
            next_population[elite_idx] = elites[j]

        population = next_population

    # Decode and show final best alignment
    decoded_best = decode_alignment(best_overall_individual, seqs_to_indices(sequences))
    # Transfer to CPU if CuPy array for string building
    if CUPY_AVAILABLE and hasattr(decoded_best, 'get'):
        decoded_best = decoded_best.get()
    aligned = indices_to_seqs(decoded_best)
    if verbose:
        print("\n" + "=" * 60)
        print("Best alignment found:")
        print("=" * 60)
        for seq in aligned:
            print(seq)
        print(f"Best fitness: {best_overall_fitness:.1f}")

    return best_overall_individual, best_overall_fitness, aligned


# ──────────────────────────────────────────────
# 7. Main entry point
# ──────────────────────────────────────────────

def main():
    import sys

    if len(sys.argv) < 2:
        print("Usage: python main.py <sequences_file> [pop_size] [generations]")
        print()
        print("File format:")
        print("  <N>")
        print("  <seq_1>")
        print("  <seq_2>")
        print("  ...")
        sys.exit(1)

    filepath = sys.argv[1]
    pop_size = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    generations = int(sys.argv[3]) if len(sys.argv) > 3 else 100

    sequences = read_sequences(filepath)

    best_individual, best_fitness, aligned = genetic_algorithm(
        sequences=sequences,
        pop_size=pop_size,
        generations=generations,
        crossover_prob=0.8,
        mutation_rate=0.1,
        tournament_size=3,
        elitism=2,
        seed=None,
        verbose=True
    )


if __name__ == "__main__":
    main()