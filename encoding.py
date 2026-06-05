try:
    import cupy as np
    CUPY_AVAILABLE = True
except ImportError:
    import numpy as np
    CUPY_AVAILABLE = False
from blosum62 import AA_TO_IDX, IDX_TO_AA


def decode_alignment(binary_matrix, sequences):
    """
    Converts a binary matrix to classical MSA (as integers/indices).

    Parameters
    ----------
    binary_matrix : np.ndarray (N, L) of uint8
        1 = amino acid at that position, 0 = gap
    sequences : list of int
        Original sequences (without gaps)

    Returns
    -------
    list of int
    """
    
    mask = binary_matrix.ravel().astype(bool)
  

    results = np.zeros(mask.shape, dtype=np.int16)

    results[mask] = sequences

    return results.reshape(binary_matrix.shape)




def encode_alignment(msa):
    """
    Converts classical MSA (as integers/indices) to a binary matrix.

    Parameters
    ----------
    msa : array-like (N x L)
        Alignment containing numeric amino acid indices, with 0 for gap.

    Returns
    -------
        Binary matrix:
        1 -> amino acid present
        0 -> gap
    """
    return msa > 0

def seq_to_indices(seq: str) -> np.ndarray:
    """Convert single sequence to indices."""
    return np.array([AA_TO_IDX[aa] for aa in seq], dtype=np.int16)

def seqs_to_indices(seqs: list) -> np.ndarray:
    """
    Convert multiple sequences to flat 1D numpy array.
    Returns all indices from all sequences concatenated.
    """
    return np.concatenate([seq_to_indices(seq) for seq in seqs])

def indices_to_seq(indices: np.ndarray) -> str:
    """Convert 1D indices array to single sequence."""
    # Convert to CPU if CuPy array for Python iteration
    if CUPY_AVAILABLE and hasattr(indices, 'get'):
        indices = indices.get()
    return ''.join(IDX_TO_AA[idx] for idx in indices)

def indices_to_seqs(indices_list: list) -> list:
    """
    Convert list of index arrays to list of sequences.
    
    Parameters:
    indices_list: list of np.ndarray (each 1D)
    
    Returns:
    list of strings
    """
    return [indices_to_seq(indices) for indices in indices_list]