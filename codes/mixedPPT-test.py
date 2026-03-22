import numpy as np
import cvxpy as cp
from itertools import combinations
from scipy import sparse
# -----------------------------
# Partition mask helpers (n=10-friendly)
# -----------------------------

def is_power_of_two(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def infer_num_qubits(d: int) -> int:
    if not is_power_of_two(d):
        raise ValueError(f"Dimension d={d} is not a power of 2, so it doesn't look like n qubits.")
    n = int(np.round(np.log2(d)))
    if 2**n != d:
        raise ValueError(f"Dimension d={d} did not match 2^n cleanly (got n={n}).")
    return n

def masks_1_rest(n: int):
    return [1 << q for q in range(n)]

def masks_2_rest(n: int):
    out = []
    for a, b in combinations(range(n), 2):
        out.append((1 << a) | (1 << b))
    return out

def masks_balanced_sample(n: int, num: int = 20, seed: int = 0):
    # sample k = n//2 subsets
    rng = np.random.default_rng(seed)
    k = n // 2
    all_bal = list(combinations(range(n), k))
    idx = rng.choice(len(all_bal), size=min(num, len(all_bal)), replace=False)

    out = []
    for t in idx:
        mask = 0
        for q in all_bal[t]:
            mask |= (1 << q)
        out.append(mask)
    return out

def bit_swap_index(i: int, j: int, mask: int, n: int):
    """
    Partial transpose on subset A swaps bits of i and j on those positions.
    mask: bitmask over qubits {0..n-1}. Bit=1 means qubit in A.
    Qubit indexing convention: bit 0 is least-significant qubit.
    """
    # Extract i' and j' by swapping selected bits
    ip = i
    jp = j
    m = mask
    while m:
        lsb = m & -m
        q = (lsb.bit_length() - 1)  # qubit index
        bi = (i >> q) & 1
        bj = (j >> q) & 1
        if bi != bj:
            # flip those bits in both ip and jp
            ip ^= (1 << q)
            jp ^= (1 << q)
        m ^= lsb
    return ip, jp
	

def build_masks_staged(n: int, total_balanced: int = 20, seed: int = 0):
    """
    Returns a list of stages, each stage is a list of masks.
    Stage 1: all 1|rest
    Stage 2: add all 2|rest
    Stage 3+: add balanced cuts progressively (in chunks)
    """
    stage1 = masks_1_rest(n)                        # 10
    stage2 = stage1 + masks_2_rest(n)               # 10 + 45 = 55
    balanced = masks_balanced_sample(n, total_balanced, seed=seed)

    # We will add balanced cuts in batches later in the solver function.
    return stage1, stage2, balanced

#___________________________
# OTHER FUNCTIONS
#___________________________
def partial_transpose_permutation_matrix(mask: int, n: int) -> sparse.coo_matrix:
    """
    Build sparse permutation K such that:
      vec(PT_A(X)) = K @ vec(X)
    using column-major vec convention: vec stacks columns (matches cvxpy.vec).
    """
    d = 2**n
    D = d * d

    rows = np.empty(D, dtype=np.int64)
    cols = np.empty(D, dtype=np.int64)
    data = np.ones(D, dtype=np.float64)

    # Column-major flatten index: pos = i + j*d
    idx = 0
    for j in range(d):
        for i in range(d):
            ip, jp = bit_swap_index(i, j, mask, n)
            pos = i + j * d
            posp = ip + jp * d
            rows[idx] = pos
            cols[idx] = posp
            idx += 1

    K = sparse.coo_matrix((data, (rows, cols)), shape=(D, D))
    return K

def sanitize_density_matrix(rho: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise ValueError(f"rho must be a square 2D array; got shape {rho.shape}")
    # Hermitize (numerical cleanup)
    rho = 0.5 * (rho + rho.conj().T)

    tr = np.trace(rho)
    if abs(tr) < tol:
        raise ValueError("Trace is ~0; this doesn't look like a valid density matrix.")
    rho = rho / tr  # normalize trace to 1

    # PSD check (tolerant): eigenvalues should be >= -small
    evals = np.linalg.eigvalsh(rho)
    min_e = evals.min()
    if min_e < -1e-8:
        print(f"Warning: rho has a negative eigenvalue {min_e:.3e}. "
              f"This may be numerical noise or an invalid rho.")
    return rho


# -----------------------------
# Main optimized PPT-mixture test
# -----------------------------
def certify_gme_ppt_mixture_staged(
    rho: np.ndarray,
    partial_transpose_permutation_matrix,  # function(mask, n) -> sparse matrix
    solver: str = "MOSEK",
    balanced_total: int = 20,
    balanced_batch: int = 5,
    seed: int = 0,
    verbose: bool = False
):
    """
    Certifies GME via PPT-mixture infeasibility in staged fashion.
    - Builds K matrices on the fly (memory optimization).
    - Tries increasing sets of partitions until infeasible or max reached.

    Returns: (certified: bool, status: str, used_partitions: int)
    """
    d = rho.shape[0]
    n = int(round(np.log2(d)))
    if 2**n != d:
        raise ValueError(f"rho dimension {d} is not 2^n.")

    # Build staged masks
    stage1, stage2, balanced = build_masks_staged(n, total_balanced=balanced_total, seed=seed)

    # Helper to solve for a given mask list
    def solve_for_masks(masks):
        # Variables
        sigmas = [cp.Variable((d, d), hermitian=True) for _ in masks]

        constraints = []
        sum_sigma = 0

        for sigma, mask in zip(sigmas, masks):
            # PSD
            constraints.append(sigma >> 0)

            # PT_A(sigma) >= 0  (build K on the fly; DO NOT STORE ALL Ks)
            K = partial_transpose_permutation_matrix(mask, n).tocsr()
            pt_vec = K @ cp.vec(sigma)
            pt_mat = cp.reshape(pt_vec, (d, d), order="F")
            constraints.append(pt_mat >> 0)

            sum_sigma += sigma

        constraints.append(sum_sigma == rho)

        prob = cp.Problem(cp.Minimize(0), constraints)

        if solver.upper() == "SCS":
            result = prob.solve(
                solver=cp.SCS,
                verbose=verbose,
                eps=1e-6,
                max_iters=20000
            )
        elif solver.upper() == "MOSEK":
            result = prob.solve(
                solver=cp.MOSEK,
                verbose=verbose
            )
        else:
            raise ValueError("solver must be 'SCS' or 'MOSEK'.")

        return prob.status

    # Stage 1: 1|rest
    print(f"[Stage 1] Testing {len(stage1)} partitions (all 1|rest).")
    status = solve_for_masks(stage1)
    if status in [cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE]:
        return True, status, len(stage1)

    # Stage 2: add all 2|rest
    print(f"[Stage 2] Testing {len(stage2)} partitions (add all 2|rest).")
    status = solve_for_masks(stage2)
    if status in [cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE]:
        return True, status, len(stage2)

    # Stage 3+: add balanced cuts in batches until balanced_total reached
    current = list(stage2)
    added = 0
    while added < len(balanced):
        take = min(balanced_batch, len(balanced) - added)
        current.extend(balanced[added:added + take])
        added += take

        print(f"[Stage 3] Testing {len(current)} partitions (added {added}/{len(balanced)} balanced).")
        status = solve_for_masks(current)
        if status in [cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE]:
            return True, status, len(current)

    # Not certified by these cuts
    return False, status, len(current)

if __name__=="__main__":
	
    rho = np.load('DM10symmetric.npy')
    rho = sanitize_density_matrix(rho)

    certified, status, used = certify_gme_ppt_mixture_staged(
    rho,
    partial_transpose_permutation_matrix=partial_transpose_permutation_matrix,
    solver="SCS",          # or "MOSEK"
    balanced_total=20,     # to reach ~75 partitions total
    balanced_batch=5,
    seed=0,
    verbose=False)

    print("Certified GME?" , certified, "| status:", status, "| partitions used:", used)
