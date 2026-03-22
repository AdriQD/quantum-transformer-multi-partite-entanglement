import pennylane as qml
from pennylane import numpy as np
import random
from Gates import CustomBeamSplitter, GatesPlaquette, GatesPlaquetteNoisy, BMNoisy, BMNoisyTWO
# Parameters


# Create device

# Available single-qubit gates
single_qubit_gates = [qml.RX, qml.RY, qml.RZ]

# Available two-qubit gates
two_qubit_gates = [CustomBeamSplitter]


def variational_graph_ansatz(edges, n_qubits,  device_name="default.mixed"):
        
        # params ha dimensione len(edges)
    @qml.qnode(qml.device(device_name, wires=n_qubits), interface="autograd")
    def LinearGraphAnsatz(params):
        for w in range(n_qubits):
            qml.Hadamard(w)
        
        for k, (i, j) in enumerate(edges):
            # ad esempio un Controlled-RZ parametrico
            qml.CRZ(params[k], wires=[i, j])

        return [qml.density_matrix([w]) for w in  range(n_qubits)]
    
    return LinearGraphAnsatz, qml.device(device_name, wires=n_qubits)
    

def make_ladder_reflectivity_test( T_o, T_i, n_qubits, device_name="default.mixed"):

	#==========================================
    # Reflectivity parameters

    #==========================================
    T_osc_ = T_o
    T_int_ = T_i
    a_ = 1.0
    b_ = 0.5
    R_params = {
        "t_osc": T_osc_,
        "t_int": T_int_,
        "a": a_,  
        "b": b_
    }
    
    total_wires = n_qubits 
    devLadder = qml.device(device_name, wires=total_wires)

    system_wires = list(range(total_wires))         # [0,1,2,...,9]
    even_wires   = list(range(0, total_wires, 2)) 
    @qml.qnode(devLadder, interface="autograd")
    def qnnLadders(weights):
        # layerst = weights.shape
        
        for idx, wire in enumerate(system_wires[:-2]):
            t = weights[idx]
            CustomBeamSplitter(t, wireA=wire, wireB=(wire + 1),Reflectivity_params=R_params)
            qml.AmplitudeDamping(0.001, wires=wire)
            qml.AmplitudeDamping(0.001, wires=wire+1)
        CustomBeamSplitter(t = weights[-1],  wireA= system_wires[-1], wireB=  0, Reflectivity_params=R_params)
        qml.AmplitudeDamping(0.001, wires=system_wires[-1])
        qml.AmplitudeDamping(0.001, wires= 0)
        return ([qml.density_matrix([w]) for w in system_wires], qml.density_matrix(wires=system_wires) )

    return (qnnLadders, devLadder)


def make_ladder_qnn(n_qubits,   device_name="default.mixed"):

	#==========================================
    # Reflectivity parameters
    # the architecture here below has been used for generating Plot 2
    #==========================================
    T_osc_ = 1.0
    T_int_ = 0.9
    a_ = 1.0
    b_ = 0.5
    R_params = {
        "t_osc": T_osc_,
        "t_int": T_int_,
        "a": a_,  
        "b": b_
    }
    
    total_wires = n_qubits 
    devLadder = qml.device(device_name, wires=total_wires)

    system_wires = list(range(total_wires))         # [0,1,2,...,9]
    even_wires   = list(range(0, total_wires, 2)) 
    #@qml.qnode(devLadder, interface="torch", diff_method="adjoint")  
    @qml.qnode(devLadder, interface="autograd")
    def qnnLadders(weights):
        # layerst = weights.shape
        
        for idx, wire in enumerate(system_wires[:-2]):
            t = weights[idx]
            CustomBeamSplitter(t, wireA=wire, wireB=(wire + 1),Reflectivity_params=R_params)
            qml.AmplitudeDamping(0.01, wires=wire)
            qml.AmplitudeDamping(0.01, wires=wire+1)
        CustomBeamSplitter(t = weights[-1],  wireA= system_wires[-1], wireB=  0, Reflectivity_params=R_params)
        qml.AmplitudeDamping(0.01, wires=system_wires[-1])
        qml.AmplitudeDamping(0.01, wires= 0)
		
        return [qml.density_matrix([w]) for w in system_wires], qml.density_matrix(wires= system_wires)
			   

    return (qnnLadders, devLadder)


def NoisyLadder_qnn(n_qubits,   device_name="default.mixed"):

	#==========================================
    # Reflectivity parameters
    # The network here is mostly used for the 5 qubits with the NISQ scenario
    # now we implement the SC+2
    #==========================================
    T_osc_ = 1.0
    T_int_ = 0.9
    a_ = 1.0
    b_ = 0.5
    R_params = {
        "t_osc": T_osc_,
        "t_int": T_int_,
        "a": a_,  
        "b": b_
    }
    
    total_wires = n_qubits 
    devLadder = qml.device(device_name, wires=total_wires)

    system_wires = list(range(total_wires))         # [0,1,2,...,9]
    even_wires   = list(range(0, total_wires, 2)) 
    #@qml.qnode(devLadder, interface="torch", diff_method="adjoint")  
    @qml.qnode(devLadder, interface="autograd")
    def qnnLadders(weights):
        # layerst = weights.shape
        
        for idx, wire in enumerate(system_wires[:-2]):
            t = weights[idx]
            BMNoisy(t, wireA=wire, wireB=(wire + 1),Reflectivity_params=R_params)
        BMNoisy(t = weights[-1],  wireA= system_wires[-1], wireB=  0, Reflectivity_params=R_params)
        BMNoisy(t = weights[-2],  wireA= system_wires[-3], wireB=  1, Reflectivity_params=R_params)


        return [qml.density_matrix([w]) for w in system_wires], qml.density_matrix(wires= system_wires)
			   

    return (qnnLadders, devLadder)

def DoubleLadder_qnn(n_qubits,   device_name="default.mixed"):

	#==========================================
    # Reflectivity parameters

    #==========================================
    T_osc_ = 1.0
    T_int_ = 0.9
    a_ = 1.0
    b_ = 0.5
    R_params = {
        "t_osc": T_osc_,
        "t_int": T_int_,
        "a": a_,  
        "b": b_
    }
    
    total_wires = n_qubits 
    devLadder = qml.device(device_name, wires=total_wires)

    system_wires = list(range(total_wires))         # [0,1,2,...,9]
    even_wires   = list(range(0, total_wires, 2)) 
    #@qml.qnode(devLadder, interface="torch", diff_method="adjoint")  
    @qml.qnode(devLadder, interface="autograd")
    def qnnLadders(weights):
        # layerst = weights.shape
        
        for idx, wire in enumerate(system_wires[:-2]):
            t = weights[idx]
            BMNoisy(t, wireA=wire, wireB=(wire + 1),Reflectivity_params=R_params)
        BMNoisy(t = weights[-2],  wireA= 9, wireB=  0, Reflectivity_params=R_params)
        BMNoisy(t = weights[-1],  wireA= 8, wireB=  1, Reflectivity_params=R_params)
        BMNoisy(t = weights[-3],  wireA= 7, wireB=  2, Reflectivity_params=R_params)
        BMNoisy(t = weights[-4],  wireA= 6, wireB=  3, Reflectivity_params=R_params)
        BMNoisy(t = weights[-5],  wireA= 5, wireB=  4, Reflectivity_params=R_params)


		

        return [qml.density_matrix([w]) for w in system_wires], qml.density_matrix(wires= system_wires)
			   

    return (qnnLadders, devLadder)

def GenericLadder_qnn(n_qubits,   device_name="default.mixed"):

	#==========================================
    # Reflectivity parameters

    #==========================================
    T_osc_ = 1.0
    T_int_ = 0.9
    a_ = 1.0
    b_ = 0.5
    R_params = {
        "t_osc": T_osc_,
        "t_int": T_int_,
        "a": a_,  
        "b": b_
    }
    
    total_wires = n_qubits 
    devLadder = qml.device(device_name, wires=total_wires)

    system_wires = list(range(total_wires))         # [0,1,2,...,9]
    even_wires   = list(range(0, total_wires, 2)) 
    #@qml.qnode(devLadder, interface="torch", diff_method="adjoint")  
    @qml.qnode(devLadder, interface="autograd")
    def qnnLadders(weights):
        # layerst = weights.shape
        
        for idx, wire in enumerate(system_wires[:-2]):
            t = weights[idx]
            BMNoisy(t, wireA=wire, wireB=(wire + 1),Reflectivity_params=R_params)
        BMNoisy(t = weights[-2],  wireA= 9, wireB=  0, Reflectivity_params=R_params)
        BMNoisy(t = weights[-1],  wireA= 8, wireB=  1, Reflectivity_params=R_params)
        BMNoisy(t = weights[-3],  wireA= 7, wireB=  2, Reflectivity_params=R_params)
        BMNoisy(t = weights[-4],  wireA= 6, wireB=  3, Reflectivity_params=R_params)
        BMNoisy(t = weights[-5],  wireA= 4, wireB= 1 , Reflectivity_params=R_params)
        BMNoisy(t = weights[-6],  wireA= 5, wireB=  2, Reflectivity_params=R_params)
        BMNoisy(t = weights[-7],  wireA= 9, wireB= 1 , Reflectivity_params=R_params)
        BMNoisy(t = weights[-8],  wireA= 8, wireB=  0, Reflectivity_params=R_params)


        return [qml.density_matrix([w]) for w in system_wires], qml.density_matrix(wires= system_wires)
			   

    return (qnnLadders, devLadder)

def ZenoEffectLadder_qnn(n_qubits,   device_name="default.mixed"):

	#==========================================
    # Reflectivity parameters

    #==========================================
    T_osc_ = 1.0
    T_int_ = 0.9
    a_ = 1.0
    b_ = 0.5
    R_params = {
        "t_osc": T_osc_,
        "t_int": T_int_,
        "a": a_,  
        "b": b_
    }
    
    total_wires = n_qubits 
    devLadder = qml.device(device_name, wires=total_wires)

    system_wires = list(range(total_wires))         # [0,1,2,...,9]
    even_wires   = list(range(0, total_wires, 2)) 
    #@qml.qnode(devLadder, interface="torch", diff_method="adjoint")  
    
    @qml.qnode(devLadder, interface="autograd")
    def qnnLadders(weights):
        # layerst = weights.shape
        
        for idx, wire in enumerate(system_wires[:-2]):
            t = weights[idx]
            BMNoisy(t, wireA=wire, wireB=(wire + 1),Reflectivity_params=R_params)
        BMNoisy(t = weights[-2],  wireA= 9, wireB=  0, Reflectivity_params=R_params)
        BMNoisy(t = weights[-1],  wireA= 8, wireB=  1, Reflectivity_params=R_params)
        qml.PhaseDamping(0.005, wires=1)
        BMNoisy(t = weights[-3],  wireA= 7, wireB=  2, Reflectivity_params=R_params)
        qml.PhaseDamping(0.005, wires= 2)
        BMNoisy(t = weights[-4],  wireA= 6, wireB=  3, Reflectivity_params=R_params)
        qml.PhaseDamping(0.005, wires= 3)
		
        BMNoisy(t = weights[-5],  wireA= 4, wireB= 1 , Reflectivity_params=R_params)
        qml.PhaseDamping(0.005, wires= 1)
        BMNoisy(t = weights[-6],  wireA= 5, wireB=  2, Reflectivity_params=R_params)
        qml.PhaseDamping(0.005, wires= 2)
        BMNoisy(t = weights[-7],  wireA= 9, wireB= 1 , Reflectivity_params=R_params)
        qml.PhaseDamping(0.005, wires= 1)
        BMNoisy(t = weights[-8],  wireA= 8, wireB=  0, Reflectivity_params=R_params)
        qml.PhaseDamping(0.005, wires= 0)

        return [qml.density_matrix([w]) for w in system_wires], qml.density_matrix(wires= system_wires)
			   

    return (qnnLadders, devLadder)

def make_random_qnn(topology: list,n_qubits=2,  device_name="default.qubit",n_gates : int=5 ):
    dev = qml.device(device_name, wires=n_qubits)
    wires = list(range(n_qubits))

    #==========================================
    # Reflectivity parameters

    #==========================================
    T_osc_ = 1.0
    T_int_ = 0.9
    a_ = 1.0
    b_ = 0.5
    R_params = {
        "t_osc": T_osc_,
        "t_int": T_int_,
        "a": a_,  
        "b": b_
    }

    # Genera una lista di entangling pairs

    # per ogni layer, un matching casuale di CNOT (accoppiamenti disgiunti)
    ent_pairs = topology
        
    weight_shape = (n_gates, )
    #@qml.qnode(dev, interface="torch", diff_method="parameter-shift" )
    @qml.qnode(dev, interface="autograd")
    def qnn(weights):
        # layerst = weights.shape
        for i in range(n_gates):
            t = weights[i]
            
            q1, q2 = ent_pairs[i]
            CustomBeamSplitter(t, wireA=q1, wireB=q2, Reflectivity_params=R_params  )
            #qml.PhaseDamping(0.01, wires=q1)
            qml.AmplitudeDamping(0.01, wires=q1)
            #qml.PhaseDamping(0.01, wires=q2)
            qml.AmplitudeDamping(0.01, wires=q2)
        #return qml.state()
        return [qml.density_matrix([w]) for w in wires]

        # output: probabilità sul qubit 0, useremo P(|1>) come p(y=1)
        #return qml.probs(wires=0)

    @qml.qnode(dev, interface="autograd")
    def qnnBeta(weights):
        # layerst = weights.shape
        for i in range(n_gates):
            t = weights[i]
            
            q1, q2 = ent_pairs[i]
            GatesPlaquette(t, wireA=q1, wireB=q2)
            #qml.PhaseDamping(0.001, wires=q1)
            qml.AmplitudeDamping(0.01, wires=q1)
            #qml.PhaseDamping(0.001, wires=q2)
            qml.AmplitudeDamping(0.01, wires=q2)
        #return qml.state()
        return [qml.density_matrix([w]) for w in wires]
    
    
    # utili per logging/diagnostica
    arch_spec = {"ent_pairs": ent_pairs, "weight_shape": weight_shape}
    return qnn, qnnBeta, dev



def MeyerWallach(psi: np.ndarray) -> float:
    """
    Calcola la misura di Meyer–Wallach Q per uno stato puro |psi> di n qubit.
    Parametri
    ---------
    psi : array complesso di shape (2**n,)
        Vettore di stato (non necessariamente normalizzato).
    Ritorna
    -------
    float
        Valore Q = 2 * (1 - (1/n) * sum_k Tr(rho_k^2)).
    """
    psi = np.array(psi, dtype=complex)
    dim = psi.size
    n = int(np.log2(dim))
    if 2 ** n != dim:
        raise ValueError("La lunghezza dello statevector deve essere una potenza di 2.")

    # normalizza per sicurezza
    norm = np.vdot(psi, psi).real
    if not np.isclose(norm, 1.0):
        psi = psi / np.sqrt(norm)

    # tensorizza in n assi di dimensione 2
    psi_t = psi.reshape([2] * n)

    purities = []
    for k in range(n):
        # porta l'asse del qubit k davanti e appiattisci gli altri
        psi_k = np.moveaxis(psi_t, k, 0).reshape(2, -1)  # (2, 2**(n-1))
        # rho_k = Tr_{resto}(|psi><psi|) = psi_k @ psi_k^\dagger
        rho_k = psi_k @ np.conj(psi_k).T                 # (2,2)
        # è già normalizzato perché |psi> è normalizzato
        purity = np.real(np.trace(rho_k @ rho_k))
        purities.append(purity)

    Q = 2.0 * (1.0 - np.mean(purities))
    # clamp numerico (capita di vedere -1e-16 ecc.)
    return float(np.clip(Q, 0.0, 1.0))


