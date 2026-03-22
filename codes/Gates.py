import pennylane as qml
from pennylane import numpy as np
import random
#import numpy as np


#a = 1 # This is the value of the scaling parameter a
#b = 0.5  # This is the value of the offset parameter b
#T_osc = 1
#T_int = 0.9

def Reflectivity(t, T_osc,T_int, a ,b ):


    reflec = T_osc / (T_int * 4 * np.pi) * (
            np.sin((2 * np.pi * t - 2 * np.pi * T_int) / T_osc) - np.sin((2 * np.pi * t) / T_osc))
    return a * reflec + b

def ReflectivitySIN(t):


    b = 0.5

    
    return b*np.sin(t )

def CustomBeamSplitter(t, wireA, wireB, Reflectivity_params : dict):

    T_osc_ = Reflectivity_params["t_osc"] 
    T_int_ = Reflectivity_params["t_int"]
    a_ = Reflectivity_params["a"]
    b_ = Reflectivity_params["b"]

    R = Reflectivity(t, T_osc_,T_int_, a_, b_ )
    #R = ReflectivitySIN(t)

    theta = 2*np.arcsin(np.sqrt(1-R))
    qml.RY(2*t/T_osc_ * np.pi, wires=wireA)

    qml.CNOT(wires=[wireB, wireA])
    qml.CRX(-theta, wires=[wireA, wireB])
    qml.CNOT(wires=[wireB, wireA])
    qml.SWAP(wires=[wireA, wireB])

def GatesPlaquette(theta,wireA,wireB):

   
    qml.RY(theta, wires=wireA)

    qml.CNOT(wires=[wireB, wireA])
    qml.CRX(-theta, wires=[wireA, wireB])
    qml.CNOT(wires=[wireB, wireA])
    qml.SWAP(wires=[wireA, wireB])

def GatesPlaquetteNoisy(theta,wireA,wireB):

   
    qml.RY(theta, wires=wireA)
    qml.PhaseDamping(0.01, wires=wireA)

    qml.CNOT(wires=[wireB, wireA])
    qml.CRX(-theta, wires=[wireA, wireB])
    qml.CNOT(wires=[wireB, wireA])
    qml.SWAP(wires=[wireA, wireB])
    qml.DepolarizingChannel(0.02, wires=wireA)
    qml.DepolarizingChannel(0.02, wires=wireA)


def BMNoisy(t,wireA,wireB, Reflectivity_params : dict):

    T_osc_ = Reflectivity_params["t_osc"] 
    T_int_ = Reflectivity_params["t_int"]
    a_ = Reflectivity_params["a"]
    b_ = Reflectivity_params["b"]

    R = Reflectivity(t, T_osc_,T_int_, a_, b_ )
    #R = ReflectivitySIN(t)
    theta = 2*np.arcsin(np.sqrt(1-R))
    
    qml.RY(2*t/T_osc_ * np.pi, wires=wireA)
    qml.PhaseDamping(0.01, wires=wireA)
    qml.CNOT(wires=[wireB, wireA])
    qml.CRX(-theta, wires=[wireA, wireB])
    qml.CNOT(wires=[wireB, wireA])
    qml.SWAP(wires=[wireA, wireB])
    qml.AmplitudeDamping(0.01, wires=wireA)
    qml.AmplitudeDamping(0.01, wires= wireB)

def BMNoisyTWO(t,wireA,wireB, Reflectivity_params : dict):

    T_osc_ = Reflectivity_params["t_osc"] 
    T_int_ = Reflectivity_params["t_int"]
    a_ = Reflectivity_params["a"]
    b_ = Reflectivity_params["b"]

    #R = Reflectivity(t, T_osc_,T_int_, a_, b_ )
    R = ReflectivitySIN(t)
    theta = 2*np.arcsin(np.sqrt(1-R))
    
    qml.RY(2*t/T_osc_ * np.pi, wires=wireA)
    qml.PhaseDamping(0.01, wires=wireA)
    qml.CNOT(wires=[wireB, wireA])
    qml.CRX(-theta, wires=[wireA, wireB])
    qml.CNOT(wires=[wireB, wireA])
    qml.SWAP(wires=[wireA, wireB])
    qml.AmplitudeDamping(0.01, wires=wireA)
    qml.AmplitudeDamping(0.01, wires= wireB)
    qml.PhaseDamping(0.005, wires=wireA)
    qml.PhaseDamping(0.005, wires=wireB)

#=======================================================================
#Renyi-PT (partial transpose) entropy metric, for entangled mixed states
#=======================================================================



def partial_transpose_qubits(rho, subsys, n_qubits=None):
    """
    Partial transpose with respect to a set of qubits `subsys`
    in an n_qubit system.

    Args:
        rho     : density matrix, shape (2**n_qubits, 2**n_qubits)
        subsys  : iterable of qubit indices (0..n_qubits-1) to transpose
        n_qubits: total number of qubits; if None, inferred from rho.shape

    Returns:
        rho_pt  : partial transpose of rho with respect to `subsys`
    """
    rho = np.asarray(rho)
    dim = rho.shape[0]
    assert rho.shape[0] == rho.shape[1], "rho must be square."

    if n_qubits is None:
        n_qubits = int(np.round(np.log2(dim)))
        assert 2**n_qubits == dim, "Dimension of rho is not 2^n."

    subsys = sorted(set(subsys))
    for q in subsys:
        assert 0 <= q < n_qubits, f"Qubit index {q} out of range."

    # reshape into tensor with indices (i_0,...,i_{n-1}, j_0,...,j_{n-1})
    shape = (2,) * (2 * n_qubits)
    rho_tensor = rho.reshape(shape)

    # swap row and column indices for each qubit in subsys
    for q in subsys:
        # swap i_q (row index) with j_q (col index at position n_qubits + q)
        rho_tensor = np.swapaxes(rho_tensor, q, n_qubits + q)

    # reshape back to matrix
    rho_pt = rho_tensor.reshape(dim, dim)
    return rho_pt


def renyi_PT_from_rho(rho, pt_subsys, n_qubits=None, alpha=2.0, log_base=2):
    """
    Rényi-α measure based on the spectrum of the partial transpose:

    E_α(ρ) = (1/(1-α)) * log( Σ_i |λ_i|^α ),  λ_i eigenvalues of ρ^{T_pt_subsys}.

    Args:
        rho       : density matrix, shape (2**n_qubits, 2**n_qubits)
        pt_subsys : iterable of qubits on which to perform partial transpose
        n_qubits  : total number of qubits; if None, inferred from rho
        alpha     : Rényi parameter (>0, !=1)
        log_base  : base of the log (2 for bits, np.e for nats, None for natural log)

    Returns:
        E_alpha   : float, Rényi-α PT measure
    """
    assert alpha > 0 and not np.isclose(alpha, 1.0), "alpha must be >0 and != 1."
    rho = np.asarray(rho)

    # partial transpose
    rho_pt = partial_transpose_qubits(rho, pt_subsys, n_qubits=n_qubits)

    # eigenvalues of partially transposed matrix
    evals = np.linalg.eigvals(rho_pt)
    evals = np.real_if_close(evals)

    # like negativity: use absolute values
    vals = np.abs(evals)

    tol = 1e-14
    vals = vals[vals > tol]
    if len(vals) == 0:
        return 0.0

    trace_alpha = np.sum(vals ** alpha)
    E = (1.0 / (1.0 - alpha)) * np.log(trace_alpha)

    if log_base is not None:
        E = E / np.log(log_base)

    return float(np.real_if_close(E))


def renyi_PT_bipartition(rho, A_subsys, n_qubits=None,
                         alpha= 0.5, log_base=2, pt_on='B'):
    """
    Rényi-α PT for an arbitrary bipartition A|B of an n-qubit system.

    Args:
        rho      : density matrix, shape (2**n_qubits, 2**n_qubits)
        A_subsys : iterable of qubit indices in subsystem A
        n_qubits : total number of qubits; if None, inferred from rho
        alpha    : Rényi parameter
        log_base : base of the log
        pt_on    : 'A' or 'B' → which side to partially transpose

    Returns:
        E_alpha  : Rényi-α PT measure for this bipartition
    """
    rho = np.asarray(rho)
    dim = rho.shape[0]
    assert rho.shape[0] == rho.shape[1], "rho must be square."

    if n_qubits is None:
        n_qubits = int(np.round(np.log2(dim)))
        assert 2**n_qubits == dim, "Dimension of rho is not 2^n."

    A = sorted(set(A_subsys))
    for q in A:
        assert 0 <= q < n_qubits, f"Qubit index {q} out of range."

    all_qubits = set(range(n_qubits))
    B = sorted(all_qubits - set(A))
    assert len(A) > 0 and len(B) > 0, "Both subsystems must be non-empty."

    pt_on = pt_on.upper()
    assert pt_on in ['A', 'B'], "pt_on must be 'A' or 'B'."

    pt_subsys = A if pt_on == 'A' else B

    return renyi_PT_from_rho(
        rho, pt_subsys=pt_subsys,
        n_qubits=n_qubits, alpha=alpha, log_base=log_base
    )

#===========================================================
# NEGATIVITY SUPPORT FUNCTION
#===========================================================



def partial_transpose_qubits(rho, subsys, n_qubits=None):
    """
    Partial transpose of a density matrix with respect to a set of qubits `subsys`.

    Args:
        rho     : density matrix, shape (2**n_qubits, 2**n_qubits)
        subsys  : iterable of qubit indices (0..n_qubits-1) to transpose
                  e.g. [1,2] means: transpose on those qubits.
        n_qubits: total number of qubits; if None, it is inferred from rho.shape

    Returns:
        rho_pt  : partially transposed density matrix
    """
    rho = np.asarray(rho)
    dim = rho.shape[0]
    assert rho.shape[0] == rho.shape[1], "rho must be square."

    if n_qubits is None:
        n_qubits = int(round(np.log2(dim)))
        assert 2**n_qubits == dim, "Dimension of rho is not 2^n."

    subsys = sorted(set(subsys))
    for q in subsys:
        assert 0 <= q < n_qubits, f"Qubit index {q} out of range."

    # reshape into tensor with indices (i_0,...,i_{n-1}, j_0,...,j_{n-1})
    shape = (2,) * (2 * n_qubits)
    rho_tensor = rho.reshape(shape)

    # swap row and column indices for each qubit in subsys
    for q in subsys:
        # swap i_q with j_q (position n_qubits + q)
        rho_tensor = np.swapaxes(rho_tensor, q, n_qubits + q)

    # reshape back to matrix
    rho_pt = rho_tensor.reshape(dim, dim)
    return rho_pt


def negativity(rho, subsystem_B, n_qubits=None):
    """
    Compute the entanglement negativity for a bipartition A|B,
    where you specify the qubits in subsystem B (the side to transpose).

    Negativity N = sum of absolute values of negative eigenvalues of rho^{T_B}.

    Args:
        rho         : density matrix, shape (2**n_qubits, 2**n_qubits)
        subsystem_B : iterable of qubit indices in subsystem B (to be transposed)
        n_qubits    : total number of qubits; if None, inferred from rho

    Returns:
        N           : float, entanglement negativity
    """
    rho_pt = partial_transpose_qubits(rho, subsystem_B, n_qubits=n_qubits)

    # eigenvalues of partially transposed matrix
    evals = np.linalg.eigvals(rho_pt)
    evals = np.real_if_close(evals)

    # sum of absolute values of the negative eigenvalues
    neg_evals = evals[evals < 0]
    N = float(np.sum(np.abs(neg_evals)))
    return N

#==============================================
#  FAST VERSION
#=============================================


def partial_transpose_qubits_fast(rho, subsys, n_qubits=None):
    """
    FAST partial transpose for qubit systems.

    Args:
        rho : density matrix of shape (2**n, 2**n)
        subsys : list of qubits on which to apply partial transpose
        n_qubits : optional, inferred if not provided

    Returns:
        rho_pt : partial transpose of rho w.r.t. subsys
    """
    rho = np.asarray(rho)
    dim = rho.shape[0]

    # Infer n_qubits if needed
    if n_qubits is None:
        n_qubits = dim.bit_length() - 1   # faster than log2 for powers of 2

    # Reshape rho into 2n indices tensor:
    # ρ[i0,i1,...,i_{n-1}, j0,j1,...,j_{n-1}]
    shape = (2,) * (2 * n_qubits)
    rho_t = rho.reshape(shape)

    # Perform PT by swapping axes for each qubit
    offset = n_qubits
    for q in subsys:
        rho_t = rho_t.swapaxes(q, q + offset)

    # Back to matrix
    return rho_t.reshape(dim, dim)


def negativity_fast(rho, subsystem_B, n_qubits=None):
    """
    FAST negativity calculation using eigvalsh (Hermitian).
    Negativity = sum of |negative eigenvalues|.
    """
    rho_pt = partial_transpose_qubits_fast(rho, subsystem_B, n_qubits)

    # eigvalsh is MUCH faster and more stable for Hermitian matrices
    evals = np.linalg.eigvalsh(rho_pt)

    # sum of |negatives|
    neg = evals[evals < 0]
    return float(-np.sum(neg))




