
import pennylane as qml
from pennylane import numpy as np
import random
from Architectures import make_random_qnn, make_ladder_qnn , make_ladder_reflectivity_test, variational_graph_ansatz, NoisyLadder_qnn,DoubleLadder_qnn, GenericLadder_qnn,  ZenoEffectLadder_qnn
#from tqdm import trange
import time
from multiprocessing import Pool
import os
import gc
from scipy.stats import uniform
#import pandas as pd
from pathlib import Path

from utils import *



def work(n_gates_):
	# Random Circuits
	#===================================================
	# Input
	# topology (list): the wanted combinations of (control,target) gates for both the
	#                   networks. This is what we call the network topology.
	# 
	# CREATE
	# (i) a random neural network, with (simulated) fermionic
	# beam splitter only, and (ii) a Plaquette, the standard variational
	# circuit version of the BM, with the same random gats. 
	# 
	# Return: the histories for both quantum network of the cost function
	#  during the training  
	#===================================================
	n_steps = 1000
	learning_rate = 0.005
	n_qubs = n_gates_
	
	topology = gates_creation(n_gates_,n_qubs)

	qnn, qnnPlaquette, dev_ = make_random_qnn(topology = topology, n_qubits=n_qubs, device_name="default.mixed", n_gates = n_gates_)
	
	init_weights_random = np.random.uniform(0, 1, size=(n_gates_,))

	start_time = time.time()
	cost_random = optimizeNew(init_weights_random, qnn,dev_, steps= n_steps, lr = learning_rate)
	end_time = time.time()
	print(f"Random Circuit optimization time: {end_time - start_time:.2f} seconds")

	start_time = time.time()
	cost_random_plaquette = optimizeNew(init_weights_random, qnnPlaquette,dev_, steps=5*n_steps, lr=learning_rate)
	end_time = time.time()

	print(f"Ladder Circuit optimization time: {end_time - start_time:.2f} seconds")

	return cost_random, cost_random_plaquette, topology

def workLadder(n_steps, nqub, lr, mixed_entanglement = False):
	# Ladder Circuits
	#=========================================================
	# Create a ladder type neural network. The ladder type has n-1 ( n is num_qubit)
	# sequential gates plus a final gate that connect the gate 0 with the last
	# one. This can be done with control on either 0 or the final wire.
	#
	#Return: the quantum network history of the cost function during training.
	#==========================================================
    n_gates = nqub 
    print(f"Creating Ladder QNN with {nqub} qubits and {n_gates} gates.")
    
    qnnLadder, devLadder = DoubleLadder_qnn(n_qubits = nqub, device_name="default.mixed")
    seed_value = 733
    rng = np.random.default_rng(seed_value)

    init_weights_ladder = rng.uniform(low=0.0, high=1.0, size= n_gates+6)
    #init_weights_ladder = np.random.uniform(0, 1, size=(n_gates,))

    start_time = time.time()
    cost_ladder = optimizeNew(init_weights_ladder, qnnLadder,devLadder, steps= n_steps, lr = lr, mixed_ent = mixed_entanglement, nqubits = nqub)
	
    end_time = time.time()
    print(f"Ladder Circuit optimization time: {end_time - start_time:.2f} seconds")

    return cost_ladder




def workLadderReflectivityTest(T_int, T_osc, n_steps ):
	# Ladder Circuits
	#=========================================================
	# Create a ladder type neural network. The ladder type has n-1 ( n is num_qubit)
	# sequential gates plus a final gate that connect the gate 0 with the last
	# one. This can be done with control on either 0 or the final wire.
	#
	#Return: the quantum network history of the cost function during training.
	#==========================================================
	
	nqub = 10
	lr = 0.005
	print(f"Creating Ladder QNN with {nqub} qubits and {n_gates} gates.")

	qnnLadder, devLadder = make_ladder_reflectivity_test( T_int, T_osc, nqub, device_name="default.mixed")
	init_weights_ladder = np.random.uniform(0, 1, size=(nqub,))

	rounds = []
	start_time = time.time()
	for _ in range(20):
		cost_ladder = optimizeNew(init_weights_ladder, qnnLadder,devLadder, steps= n_steps, lr = lr)
		end_time = time.time()
		print(f"Ladder Circuit optimization time: {end_time - start_time:.2f} seconds")
		min_ = np.min(cost_ladder[1]['loss'])
		rounds.append(min_)
		
	return (np.mean(rounds),np.var(rounds), T_int, T_osc)


def workLinearGraph(edges, n_steps , lr):
	# Ladder Circuits
	#=========================================================
	# Create a ladder type neural network. The ladder type has n-1 ( n is num_qubit)
	# sequential gates plus a final gate that connect the gate 0 with the last
	# one. This can be done with control on either 0 or the final wire.
	#
	#Return: the quantum network history of the cost function during training.
	#==========================================================
	
	nqub = len(edges)+1
	lr = 0.005
	print(f"Creating Linear GRAPH QNN with {nqub} qubits ")

	qnnGraph, devGraph = variational_graph_ansatz( edges,n_qubits = nqub, device_name="default.mixed")
	init_weights_ladder = np.random.uniform(0, 1, size=(nqub,))

	rounds = []
	start_time = time.time()

	for _ in range(1):
		cost_linearGraph = optimizeNew(init_weights_ladder, qnnGraph, devGraph, steps= n_steps, lr = lr)
		end_time = time.time()
		print(f"LINEAR GRAPH Circuit optimization time: {end_time - start_time:.2f} seconds")

	return cost_linearGraph

def gates_creation(ngates,nqubs):
	wires = list(range(nqubs))
	
	pairs =[]
	for _ in range(ngates):
		q1 = q2 = 0
		while q1 == q2:
			q1, q2 = random.sample(wires, 2)
		pairs.append((q1, q2))
	return list(pairs)

if __name__ == "__main__":

	#n_qubits = 15
	#leading parameter is n_gates
	
	n_gates = 10
	n_steps = 1000
	learning_rate = 0.005
	n_trials = 5
	monte_carlo_experiments = 10
	#ncpu = os.cpu_count()
	ncpu = 2
	Renyi = True
	command = "Ladder"
	savingPath = Path("densityMatrix")
	savingPath.mkdir(parents=True, exist_ok=True)
	filePath = savingPath / 'mm20'

	if command == "Montecarlo":
	
		print(f"Using {ncpu} CPUs for Monte Carlo simulations with {monte_carlo_experiments} experiments each.")
	
		experiments = [n_gates for _ in range(monte_carlo_experiments)]
		print(len(experiments))
		
		with Pool(processes=ncpu) as p:
			MC = p.map(work, experiments)
	 	
	
		df_results = pd.DataFrame(MC, columns=["BeamSplitter", "plaquette", "topology"])
		output_path = os.path.join(os.path.dirname(__file__), "NOISY2_monte_carlo_res_5qubits.pkl")
		df_results.to_pickle(output_path)
		print(f"I FINISHED WITH RANDOM QNN, output dimension is {df_results.shape}")
		print(f"Saved pandas DataFrame with list columns to {output_path}")
		
	elif command == "Ladder":

		import json
		print('RUNNING THE LADDER')
		
		history = workLadder(n_steps, n_gates, lr = learning_rate, mixed_entanglement = True)
		d = {'reflectivities': str(history[0]), 'history': history[1]['loss']}
		if Renyi:
			d = {'reflectivities': str(history[0]), 'history': history[1]['loss'], 'negativity':history[1]['negativity']}
		#print(d)
		#import pdb; pdb.set_trace()
		
		with open( filePath , "w",encoding="utf-8") as f:
			json.dump(d, f, ensure_ascii=False, indent=2)
		print('I finished and saved the LADDER')

	

	elif command == "reflectivityTest":
		from itertools import product
		T_oList = [0.3,0.5,0.7,0.9,1.1,1.3]
		T_intList = [0.3,0.5,0.7,0.9,1.1,1.3]
		prods = product(T_oList, T_intList)
		prods = [list(el) for el in prods]
		
		experiments = [el+[2000] for el in prods]
		print(experiments[:3])
		#import pdb; pdb.set_trace()
		
		with Pool(processes=ncpu) as p:
			Rmap = p.starmap(workLadderReflectivityTest, experiments)

		np.save("NOISYReflectivities5qubs.npy", Rmap, allow_pickle = True)
	

	elif command == "graph":
		import json
		#define the linear graph state, which is the closetst to our ladder
		graph_edges = [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(7,8),(8,9)]
		n_qubits = 10
			
		history = workLinearGraph(graph_edges, n_steps= n_steps, lr = learning_rate)
		d = {'reflectivities': str(history[0]), 'history': history[1]['loss']}
		print("SAVING THE GRAPH RESULTS")
		#import pdb; pdb.set_trace()
		with open('Ladder/LinearLadder-10QUBS', "w",encoding="utf-8") as f:
			json.dump(d, f, ensure_ascii=False, indent=2)
		print('I finished the LINEAR GRAPH')


		



		
	