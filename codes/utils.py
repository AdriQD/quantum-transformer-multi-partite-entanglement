import pennylane as qml
from pennylane import numpy as np
from Gates import renyi_PT_bipartition, negativity, negativity_fast
from contextlib import nullcontext
import gc

def loss(params,model):
	rhos,_ = model(params)
	purities = np.array([np.real(np.trace(rho @ rho)) for rho in rhos])
  
	Q = 2.0 * (1.0 - np.mean(purities))
   
	return 1-np.clip(Q, 0.0, 1.0)

def weighted_loss(params, model):
    rhos,_ = model(params)
    purities = np.array([np.real(np.trace(rho @ rho)) for rho in rhos])
	
    weigthed = np.array([ 1.3*p for p in purities[4:]])
    newp = np.hstack((purities[:4],weighted))
    Q = 2.0 * (1.0 - np.mean(newp))

    return 1-np.clip(Q, 0.0, 1.0)

def Renyi(params,model,nqubs ):
	
	_, FullRho = model(params)
	tirth = renyi_PT_bipartition(FullRho, A_subsys = [0,1], n_qubits = nqubs)
	halved =  renyi_PT_bipartition(FullRho, A_subsys = [2,3,4], n_qubits = nqubs)
	
	return tirth, halved

def negativity_loss(params, model, nqubs , sub_s):
    _, FullRho = model(params)
    np.save('densityMatrix/DM10symmetric.npy', np.array(FullRho))
    return negativity_fast(FullRho, subsystem_B = sub_s, n_qubits = nqubs)

def optimizeNew(weights, model, dev, *, steps=400, lr = 5e-3, clip_grad=None,
			 patience=20, min_delta=1e-6, verbose=True, track=False, mixed_ent = False, nqubits =None):
	opt = qml.GradientDescentOptimizer(stepsize=lr)
	history = {"loss": [], "negativity":[]}
	print('HERE THE NQUBITS CONSIDERED', nqubits)
	
	best_w = weights.copy()
	best_loss = np.inf
	bad_count = 0

	tracker_ctx = qml.Tracker(dev) if track else None
	ctx = tracker_ctx if track else nullcontext()

	with ctx:
		for step in range(steps):
			weights, curr_loss = opt.step_and_cost(lambda w: loss(w, model), weights)

			if clip_grad is not None:
				g = qml.grad(lambda w: loss(w, model))(weights)
				parts = g if isinstance(g, (list, tuple)) else [g]
				gn = np.sqrt(sum([(pi**2).sum() for pi in parts]))
				if gn > clip_grad:
					scale = clip_grad / (gn + 1e-12)
					weights = weights - opt.stepsize * (1 - scale) * g

			history["loss"].append(curr_loss)
			if mixed_ent:
				negA = negativity_loss(weights,model, nqubs = nqubits,sub_s= [5,6,7,8,9])
				negB = negativity_loss(weights,model, nqubs = nqubits,sub_s= [0,1,2,3])
				history["negativity"].append((negA, negB))

			if curr_loss + min_delta < best_loss:
				best_loss = curr_loss
				best_w = weights.copy()
				bad_count = 0
			else:
				bad_count += 1
				if bad_count >= patience:
					if verbose:
						print(f"Early stop at step {step:3d} | best loss {best_loss:.6f}")
					break

			#if verbose and (step % 25 == 0 or step == steps - 1):
			#	print(f"Step {step:3d} | Loss = {curr_loss:.6f}")
	if track:
		history["tracker"] = tracker_ctx.history
	del(model)
	gc.collect()

	return best_w, history