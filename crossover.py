try:
    import cupy as np
    CUPY_AVAILABLE = True
except ImportError:
    import numpy as np
    CUPY_AVAILABLE = False

def crossover_with_mask(A, B, mask=None, p=0.5):
    """Element-wise crossover with a binary mask."""
    if mask is None:
        mask = np.random.rand(*A.shape) < p
    return (A & mask) | (B & ~mask)

def repair_row_by_sorting(row, target_sum):
    """
    Repair a single row (1D) so that its sum equals target_sum.

    Method: random keys, sorting, flipping the first needed bits.
    Easy to parallelize on GPU (block sort).
    """
    current_sum = int(np.sum(row))
    target_sum = int(target_sum)
    diff = current_sum - target_sum
    if diff == 0:
        return row

    n = len(row)
    keys = np.random.rand(n)               # random keys for each column
    order = np.argsort(keys)               # sorting (on GPU: BlockRadixSort)

    # Convert to CPU if CuPy array for Python iteration
    if CUPY_AVAILABLE and hasattr(order, 'get'):
        order = order.get()
        row = row.get()

    if diff > 0:   # too many ones — flip `diff` ones to 0
        changed = 0
        for idx in order:
            if row[idx] == 1:
                row[idx] = 0
                changed += 1
                if changed == diff:
                    break
    else:          # too few ones — flip `need` zeros to 1
        need = -diff
        changed = 0
        for idx in order:
            if row[idx] == 0:
                row[idx] = 1
                changed += 1
                if changed == need:
                    break
    return row

def crossover_repair(A, B, p=0.5):
    """
    Crossover with mask (prob. p) and row-sum repair.

    Assumes each row of A and B has the same number of ones (not
    necessarily uniform across rows).
    """
    C = crossover_with_mask(A, B, p=p)
    target_sums = A.sum(axis=1)            # or B.sum(axis=1) — assumed equal
    for r in range(A.shape[0]):
        C[r] = repair_row_by_sorting(C[r], target_sums[r])
    return C