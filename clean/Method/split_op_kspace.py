 
import numpy as np
# jit
import time
from scipy.fft import fft, ifft
import matplotlib.pyplot as plt
# from numba import jit, objmode
#two subspaces in the overall Hilbert space, one for the excitonic part and the other for the photonic part, all declared together in one vector
class Bunch:
    def __init__(self, **kwds):
        self.__dict__.update(kwds)

def initElectronic(fname):#change the initialization
    c= np.load(fname) ## mention the initial wavefunction file name that was generated from initMC
    return c# hence use function findwf to generate actual wave function ,not findwfseed"""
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


# Split operator function
def splitEvolution(parameters, ε0, E2, V2, dt, ct):
    Nlayer = parameters.Nlayer
    Rlz = parameters.Rlz
    Lz = parameters.Lz
    kz = parameters.kz
    az = parameters.az
    ω0 = parameters.ω0
    NormN = parameters.NormN

    tlc2 = np.zeros(2, dtype=complex)

    # Transforming the basis to the new single state coupled to the cavity
    tlc2[0] = sum([cm * sinm for cm, sinm in zip(ct[:-1], np.sin(kz*((Rlz * az) + Lz/2))/NormN)]) # ∑m cm * cos(kz * Rzm) 
    tlc2[1] = ct[-1] # Ph0ton state which remains unchanged

    # Applying V2 operaor 
    tlc2p = np.dot(V2, tlc2)

    # applying the exponential matrix
    tlc2p_E =  np.exp(-1.j * E2 * dt) * tlc2p

    # Applying complex conjugate of the V2 operaor 
    tlc2p_p = np.dot(np.conjugate(V2.T), tlc2p_E)
    #ϵ0 += (param.Nex-1)*(param.U)*(np.abs(Ψ[:param.Nsite])**2)
    Δc = tlc2p_p[0] - (tlc2[0] * np.exp(-1.j * ε0 * dt))
    cdt = np.zeros(Nlayer+1, dtype=complex)
    cdt[:-1] = cdt[:-1] + ct[:-1] * np.exp(-1.j * ε0 * dt)
    cdt[:-1] = cdt[:-1] + Δc * np.sin(kz * ((Rlz * az) + Lz/2))/NormN
    cdt[-1] = tlc2p_p[-1] 
    return cdt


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
    tp0 = time.time()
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
    ct_trot[:Nsite*Nlayer] = np.exp(-1.j * 0.5 * dat.Hij * dt) * ct_trot[:Nsite*Nlayer]
    ct_trot[Nsite*Nlayer:] = np.exp(-1.j * 0.5 * dat.HLoss * dt) * ct_trot[Nsite*Nlayer:]
    ct_trot2D = np.reshape(ct_trot[:Nsite*Nlayer], (Nlayer, Nsite)).T
    ct_trot[:Nsite*Nlayer]= (fft(ct_trot2D, axis=0, norm = "ortho").T).flatten()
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
    tev1 =  time.time()
    ct_trot = Ushufrev(parameters, ct_shuf)
    ict_trot2D = np.reshape(ct_trot[:Nsite*Nlayer], (Nlayer, Nsite)).T
    ct_trot[:Nsite*Nlayer]= (ifft(ict_trot2D, axis=0, norm = "ortho").T).flatten()
    ct_trot[Nsite*Nlayer:] = np.exp(-1.j * 0.5 * dat.HLoss * dt) * ct_trot[Nsite*Nlayer:]
    ct_trot[:Nsite*Nlayer] = np.exp(-1.j * 0.5 * dat.Hij * dt) * ct_trot[:Nsite*Nlayer]
    return ct_trot
 #@jit(nopython=False)
def Force(dH0, ci,param):
    #dynamic disorder
    F = -dH0 
    ndof=len(dH0)
    F -= param.γ * (ci.conjugate()*ci).real[:ndof]* param.Nex #proportional to the number of excitons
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
        ci = propagateCi(par, dat, ci, dtE)  
    #ci /= np.sum(ci.conjugate()*ci) 
    dat.ci = ci * 1.0 

    # ======= Nuclear Block ==================================
    dat.R += v * par.dtN + 0.5 * F1 * par.dtN ** 2 / par.M
    
    #------ Do QM ----------------
    dat.dH0  = par.dHel0(dat.R)
    #-----------------------------
    F2 = Force(dat.dH0, dat.ci,par) # force at t2
    v += 0.5 * (F1 + F2) * par.dtN / par.M
    dat.F1 = F2
    dat.P = v * par.M
    # ======================================================
    # half electronic evolution
    for t in range(int(np.ceil(EStep/2))):
        ci = propagateCi(par, dat, ci, dtE)  
    #ci /= np.sum(ci.conjugate()*ci) # to ensure normalization 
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
    N_Pht = parameters.N_Pht
    initState = parameters.initState # intial state
    nskip = parameters.nskip
    #---------------------------
    if NSteps%nskip == 0:
        pl = 0
    else :
        pl = 1        
    Esteps = int(parameters.dtN/parameters.dtE)
    rho_ensemble = np.zeros((1 + Nsite * parameters.Nlayer + parameters.N_Pht, NSteps//nskip + pl))

    
    tinit0 = time.time()
    # Call function to initialize mapping variables
    print("Initial state:", time.time() - tinit0)
    for itraj in range(NTraj):
        seednum = parameters.SEED + itraj + int(time.time() * 0.00001)
        print("Seednum: ", seednum)
        # Trajectory data
        dat.Enoncouple = Enoncouplefunc(parameters)
        dat.R, dat.P = parameters.initR(seednum)
        dat.ci = initElectronic(parameters.fname) # np.array([0,1])
        # set propagator
        vv  = VelVer

        #----- Initial QM --------
        dat.Hij = dat.R * parameters.γ
        dat.dHij = (parameters.ω**2) * dat.R
        dat.dH0  = parameters.dHel0(dat.R)
        dat.HLoss = -1.j * parameters.Γ * 0.5
        dat.F1 = Force(dat.dH0, dat.ci,parameters) # Initial Force
        #----------------------------
        iskip = 0 # please modify
        t0 = time.time()
        for i in range(NSteps): # One trajectory
            dat = vv(dat)
            #------- ESTIMATORS-------------------------------------
            if (i % nskip == 0):
                rho_ensemble[0,iskip] = i*NTraj
                cph = fft(dat.ci[Nsite * parameters.Nlayer:], norm = 'ortho')
                rho_ensemble[1:Nsite * parameters.Nlayer+1,iskip] += np.abs(dat.ci[:Nsite * parameters.Nlayer])**2 
                rho_ensemble[Nsite *parameters.Nlayer+1:,iskip] += np.abs(cph)**2 
                iskip += 1
            #-------------------------------------------------------        
        time_taken = time.time()-t0
        print(f"Time taken: {time_taken} seconds")
    return rho_ensemble/NTraj