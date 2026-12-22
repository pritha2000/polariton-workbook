import numpy as np
from scipy.fft import fft, ifft
import matplotlib.pylab as plt
# jit
import time
# from numba import jit, objmode

class Bunch:
    def __init__(self, **kwds):
        self.__dict__.update(kwds)


############################################################################################################
# Monte Carlo Method
def Epol(param):
    Nsite = param.Nsite
    def Hlayer(i):
        h22 = np.zeros((2,2))
        h22[0,0] = param.εk[i]
        h22[1,1] = param.ωk[i]
        NormN = param.NormN
        h22[0,1] = param.g * np.sqrt(param.ω0/param.ωk[i]) * NormN
        h22[1,0] = h22[0,1]
        return np.linalg.eigh(h22)


    U = np.zeros((2, Nsite), dtype='complex128')
    Epl = np.zeros((Nsite), dtype='complex128')
    for i in range(Nsite):
        Ek, Vk = Hlayer(i)
        U[:,i] = Vk[:, param.branch]
        Epl[i] = Ek[param.branch]
    return Epl, U








# This function is used in split operator method to tiem evolve those k's with no coupling to the cavity
def Enoncouplefunc(parameters):
    Nsite = parameters.Nsite
    Nlayer = parameters.Nlayer
    Npht = parameters.N_Pht
    εk = parameters.εk
    mask = parameters.mask
    mirrormask = list(map(bool, 1-mask*1))
    Enoncouple = np.zeros(Nlayer * Nsite + Npht)
    for nl in range(Nlayer):
        Enoncouple[nl*(Nsite - Npht): (nl+1)*(Nsite - Npht)] = εk[mirrormask]
    return Enoncouple


# This function is used in split operator method to shuffle the state in the block diagonal order
def Ushuf(parameters, ci): #This unitary rotates state  to the block digonal order
    N = parameters.Nsite
    Nlayer = parameters.Nlayer
    Npht = parameters.N_Pht
    mask = parameters.mask
    mirrormask = list(map(bool, 1-mask*1))
    # This ci is for test
    ###ci = np.arange(N*Nlayer)
    ###ci = np.concatenate((ci, np.arange(N*Nlayer, N*Nlayer + N)[mask]))
    #print("\nci: \n", ci)
    ci_sh = np.reshape(ci[:N * Nlayer], (Nlayer, N)).T
    #print("msk:", mask)
    ci_sh_int = (ci_sh[mask, :]).T
    ci_sh_int = np.vstack((ci_sh_int, ci[N * Nlayer:]))
    ci_sh_noint = ci_sh[mirrormask, :]
    cishuf = np.concatenate(((ci_sh_noint.T).flatten(), (ci_sh_int.T).flatten()))
    #print("cishuf: \n", cishuf)
    return cishuf

# This function is used in split operator method to shuffle BACK the state into the non-block diagonal order
def Ushufrev(parameters, ci): #This unitary rotates state back to the non-block digonal order
    N = parameters.Nsite
    Nlayer = parameters.Nlayer
    Npht = parameters.N_Pht
    mask = parameters.mask
    mirrormask = list(map(bool, 1-mask*1))
    ci_sh_noint = np.reshape(ci[:Nlayer*(N - Npht)], (Nlayer, N-Npht)).T
    ci_sh_int = np.reshape(ci[Nlayer*(N - Npht):], (Npht, Nlayer+1))
    # print("ci_sh_int = \n", ci_sh_int)
    # print("ci_sh_noint = \n", ci_sh_noint)
    cireshuf = np.zeros((N, Nlayer), dtype=complex)
    cireshuf[mask, :] = ci_sh_int[:,:-1]
    cireshuf[mirrormask, :] = ci_sh_noint[:,:]
    cireshuf = np.concatenate(((cireshuf.T).flatten(), (ci_sh_int[:,-1]).flatten()))
    #print("cireshuf compare: ", max(abs(cireshuf-np.arange(N*Nlayer+Npht))))
    return cireshuf



def BlocksED(parameters):
    Nsite = parameters.Nsite
    ω0 = parameters.ω0
    ωk = parameters.ωk
    εk = parameters.εk
    g = parameters.g
    NormN = parameters.NormN
    mask = parameters.mask
    E2s = []
    V2s = []
    for n in range(Nsite):
        if mask[n] == True:
            H2 = np.zeros((2,2), dtype=complex)
            H2[0,0] = εk[n]
            H2[1,1] = ωk[n]
            H2[0,1], H2[1,0] = np.sqrt(ω0/ωk[n]) * g * NormN,    np.sqrt(ω0/ωk[n]) * g * NormN
            E2,V2 = np.linalg.eigh(H2)
            E2s.append(E2)
            V2s.append(V2)
    return E2s, V2s


def propagateCi(parameters, dat, ci, dt):
    Enoncouple = dat.Enoncouple
    Nsite = parameters.Nsite
    Nlayer = parameters.Nlayer
    Npht = parameters.N_Pht
    εk = parameters.εk
    kz = parameters.kz
    az = parameters.az
    Lz = parameters.Lz
    Rlz = parameters.Rlz
    mask = parameters.mask
    NormN = parameters.NormN
    Ndiag = (Nsite - Npht) * Nlayer

    ct_trot = ci + 0.j

    
    #ct_trot = np.exp(-1.j * 0.5 * dt * dat.Hij) * ct_trot
    εl= - 1j * parameters.Γ/2
    ϵ0  = parameters.γ * dat.R
    ϵ0 += (parameters.Nex-1)*(parameters.U)*(np.abs(ct_trot[:parameters.Nsite])**2)
    ct_trot[:parameters.Nsite] = ct_trot[:parameters.Nsite] * np.exp(-1j * (0.5*ϵ0 * dt))
    ct_trot[parameters.Nsite:] = ct_trot[parameters.Nsite:] * np.exp(-1j * (0.5*εl * dt))
    
 
    ct_trot2D = np.reshape(ct_trot[:Nsite*Nlayer], (Nlayer, Nsite)).T
    ct_trot[:Nsite*Nlayer]= (fft(ct_trot2D, axis=0, norm = "ortho").T).flatten()
    # for nl in range(Nlayer):
    #     ct_trot[Nsite*nl:Nsite*(nl+1)] = fft(ct_trot[Nsite*nl:Nsite*(nl+1)], norm = 'ortho')
 
    ct_shuf = Ushuf(parameters, ct_trot)
 

    ct_shuf = np.exp(-1.j * dt * Enoncouple) * ct_shuf

     ##----------------------------------------------
    # converting the 1D array to 2D array of each block
    cres1 = np.reshape(ct_shuf[Ndiag : Ndiag + (Npht)*(Nlayer+1)], (Npht, Nlayer+1))
    cres2 = np.zeros((Npht, 2), dtype=complex)
    ###----------------- tlc2 in splitEvolution
    cres2[:, 0] =  cres1[:,:-1] @ (np.sin(kz*((Rlz * az) + Lz/2))/NormN)
    cres2[:, 1] = cres1[:,-1]
    ###----------------- tlc2p in splitEvolution
    cres3 = np.matmul(dat.V2_list, cres2.reshape((Npht, 2, 1))).reshape((Npht, 2))
    ###----------------- tlc2p_E in splitEvolution
    cres4 = np.exp(-1.j * np.array(dat.E2_list) * dt) * cres3
    ###----------------- tlc2p_p in splitEvolution
    cres5 = np.matmul(np.transpose(np.conjugate(dat.V2_list), axes=(0, 2, 1)), cres4.reshape((Npht, 2, 1))).reshape((Npht, 2))
    ###----------------- Δc in splitEvolution
    Δc = cres5[:,0].T - cres2[:,0] * np.exp(-1.j * εk[mask] * dt)
    cdtres = np.zeros((Npht, Nlayer + 1), dtype=complex)
    ###----------------- first cdt[:-1] in splitEvolution
    cdtres[:, :-1] = cdtres[:,:-1] + (cres1[:, :-1].T * np.exp(-1.j * εk[mask] * dt)).T
    ###----------------- second cdt[:-1] in splitEvolution
    cdtres[:, :-1] = cdtres[:, :-1] + np.outer(Δc , np.sin(kz*((Rlz * az) + Lz/2))/NormN)
    ###----------------- second cdt[:-1] in splitEvolution
    cdtres[:, -1] = cres5[:, 1]
    ct_shuf[Ndiag : Ndiag + (Npht)*(Nlayer+1)] = cdtres.flatten()
    ##----------------------------------------------
 
 
    ct_trot = Ushufrev(parameters, ct_shuf)
 
 
    ict_trot2D = np.reshape(ct_trot[:Nsite*Nlayer], (Nlayer, Nsite)).T
    ct_trot[:Nsite*Nlayer]= (ifft(ict_trot2D, axis=0, norm = "ortho").T).flatten()
    # for nl in range(Nlayer):
    #     ct_trot[Nsite*nl:Nsite*(nl+1)] = ifft(ct_trot[Nsite*nl:Nsite*(nl+1)], norm = 'ortho')
 
    #print("Fourier transform = ", (tfft1-tfft0) + (tfft3-tfft2))

    ϵ0  = parameters.γ * dat.R
    ϵ0 += (parameters.Nex-1)*(parameters.U)*(np.abs(ct_trot[:parameters.Nsite])**2)
    ct_trot[:parameters.Nsite] = ct_trot[:parameters.Nsite] * np.exp(-1j * (0.5*ϵ0 * dt))
    ct_trot[parameters.Nsite:] = ct_trot[parameters.Nsite:] * np.exp(-1j * (0.5*εl * dt))
    #ct_trot = np.exp(-1.j * 0.5 * dt * dat.Hij) * ct_trot
 
    return ct_trot


def Force(par, dH0, ci):
    F = -dH0  
    ndof = len(dH0)
    F -= par.γ * (ci.conj() * ci).real[:ndof]* par.Nex 
    return F

def VelVer(dat) : 
    par =  dat.param
    v = dat.P/par.M
    F1 = dat.F1 
    # electronic wavefunction
    ci = dat.ci * 1.0
    
    EStep = int(par.dtN/par.dtE)
    dtE = par.dtN/EStep

    # half electronic evolution
    for t in range(int(np.floor(EStep/2))):
        ci = propagateCi(par, dat, ci, dtE)#propagateCi(ci, dat.E0, dat.V0, dat.Hij, dtE)  
    #ci /= np.sum(ci.conjugate()*ci) 
    dat.ci = ci * 1.0 

    # ======= Nuclear Block ==================================
    #print("v:\n", dat.P, par.M)
    #print("Fi:\n", F1)
    dat.R += v * par.dtN + 0.5 * F1 * par.dtN ** 2 / par.M
    
    #------ Do QM ----------------
    
    dat.dH0  = par.dHel0(dat.R)
    #-----------------------------
    F2 = Force(par, dat.dH0, dat.ci) #Force(par.γ, dat.dH0, dat.ci) # force at t2
    v += 0.5 * (F1 + F2) * par.dtN / par.M
    dat.F1 = F2
    dat.P = v * par.M
    # ======================================================
    # half electronic evolution
    for t in range(int(np.ceil(EStep/2))):
        ci = propagateCi(par, dat, ci, dtE) 
    #ci /= np.sum(ci.conjugate()*ci)  
    dat.ci = ci * 1.0 

    return dat


def pop(dat):
    ci =  dat.ci
    return np.outer(ci.conjugate(),ci)

def runTraj(parameters):
    #------- Seed --------------------
    try:
        np.random.seed(parameters.SEED)
    except:
        pass
    #------------------------------------
    ## Parameters -------------
    dat = Bunch(param =  parameters )
    NSteps = parameters.NSteps
    NTraj = parameters.NTraj
    Nsite = parameters.Nsite
    Nlayer = parameters.Nlayer
    Npht = parameters.N_Pht
    NStates = parameters.NStates
    initState = parameters.initState # intial state
    nskip = parameters.nskip
    a = parameters.a
    ωk = parameters.ωk
    mask = parameters.mask
    ke = parameters.ke
    kph = ke[mask]
    Rn = parameters.Rn
    # Electronic Hamiltonian with no disorder

    
    #---------------------------
    if NSteps%nskip == 0:
        pl = 0
    else :
        pl = 1
    rho_ensemble = np.zeros((1 + Nsite * Nlayer + Npht, NSteps//nskip + pl), dtype=complex)
    rho_ensemble_real = np.zeros((1 + Nsite * Nlayer + Npht, NSteps//nskip + pl), dtype=complex)

    
    # Ensemble
    
    dat.Enoncouple = Enoncouplefunc(parameters)
    dat.E2_list, dat.V2_list = BlocksED(parameters)
    dat.Pht_ks = np.arange(Nsite)[mask]
    tinit0 = time.time()
    # Call function to initialize mapping variables
    dat.ct0 = np.load(parameters.fname) # np.array([0,1])
    
    print("Initial state:", time.time() - tinit0)
    for itraj in range(NTraj):
        seednum = parameters.SEED + itraj + int(time.time() * 0.00001)
        print("Seednum: ", seednum)
        # Trajectory data
        dat.R, dat.P = parameters.initR(seednum)
        
        # set propagator
        vv  = VelVer
        dat.ci = dat.ct0[:] * 1.0
        #----- Initial QM --------
         
        #dat.dHij = parameters.dHel(dat.R) 
        dat.dH0  = parameters.dHel0(dat.R)
        dat.F1 = Force(parameters, dat.dH0, dat.ci) # Initial Force
        #----------------------------
        iskip = 0 # please modify
        t0 = time.time()
        for i in range(NSteps): # One trajectory
            #------- ESTIMATORS-------------------------------------
            #print(i)
            if (i % nskip == 0):
                #Eikn = np.exp(-1.j * np.outer(Rn, kph * a))/np.sqrt(Nsite)
                rho_ensemble[0,iskip] += i * parameters.dtN
                cph = fft(dat.ci[Nsite * Nlayer:], norm = 'ortho')
                rho_ensemble[1:Nsite * Nlayer+1,iskip] += np.abs(dat.ci[:Nsite * Nlayer])**2 
                rho_ensemble[Nsite * Nlayer+1:,iskip] += np.abs(cph)**2 

                cex = ifft(dat.ci[:Nsite], norm = 'ortho')
                rho_ensemble_real[0,iskip] += i * parameters.dtN
                creal = dat.ci * 0.0
                creal[:Nsite] = cex
                creal[Nsite:] = dat.ci[Nsite:]
                rho_ensemble_real[1:,iskip] += np.abs(creal)**2
                iskip += 1
            #-------------------------------------------------------
            dat = vv(dat)
        time_taken = time.time()-t0
        print(f"Time taken: {time_taken} seconds")

        

    return rho_ensemble/NTraj,  rho_ensemble_real/NTraj,  
