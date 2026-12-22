 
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

"""def initElectronic(parameters, dat, initState = 0):#change the initialization
    initype = parameters.initype
    Nsite = parameters.Nsite
    Npht = parameters.N_Pht# findwfseed does NOT generate the initial wavefunction, it only finds the seed for the wavefunction,
    c=np.load('/scratch/user/u.pg230133/GPpolariton/InitialStates/InitState_Nlayer=1_E0=2.90_dE=25.npy') ## mention the initial wavefunction file name that was generated from initMC
    return c# hence use function findwf to generate actual wave function ,not findwfseed"""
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

def initElectronicOPT(param, ntry = 50000):
    """ 
    branch = 0 means LP
    branch = -1 means UP
    """
    branch = param.branch
    E0= param.E0
    dE = param.dE
    Nsite = param.Nsite
 
 
    k = param.ke
    Epl, U = Epol(param)
    # Finding the initial state
    idx = np.arange(len(Epl))[(Epl>E0 - dE/2) & (Epl< E0 + dE/2)] 

    ns = len(idx)
    print("number of initial states = ", ns)

    a = np.ones((ns))/ns**0.5 + 0j

    def minimizeF(c) :
        N = len(c)
        n = np.arange(len(c)) - N//2
        return np.sum(n**2 * c.conj() * c).real

    u = np.exp(1j * np.outer(k[idx] * param.a, np.arange(Nsite)))
    c =  np.einsum('kj, k -> j', u, a)  
    c = c/np.sum(c.conj() * c)**0.5
    accept = 0
    x2old = minimizeF(c)
    ax, fig = plt.subplots()
    for i in range(ntry):   
        a2 = a * 1.0
        θ = np.random.random() * 2 * np.pi
        A = (np.random.random() - 0.5)
        a2[np.random.choice(np.arange(len(a)))] += A * np.exp(1j * θ)
        a2 = (a2 + a2[::-1])
        a2 = a2/np.sum(np.abs(a2)**2)**0.5

        # cthis =   np.einsum('kj, k -> j', u, a2)  
        # cthis = cthis/np.sum(cthis.conj() * cthis)**0.5
        # x2new = minimizeF(cthis)
        aOPT = np.zeros((Nsite), dtype='complex128')
        aOPT[idx] = a2
        Cik = np.einsum('ik, k -> ik', U, aOPT) 
        ψex = np.fft.ifft(Cik[0,:], norm='ortho')
        x2new = minimizeF(ψex)
        
        if x2new < x2old:
            a = a2 * 1.0
            x2old = x2new
            accept += 1
            #print(accept)
            if accept % 10 == 0:
                
                plt.scatter(i, np.log(x2new), c ='black')
 
                print("x2 = ", x2old)
            
    c = ψex
    aFull =  np.zeros((Nsite), dtype='complex128')
    aFull[idx] = a
    plt.savefig(f'./InitialStates/Convergance_E0={param.E0 / param.eV:.2f}_dE={int(param.dE / param.eV * 1000)}.png')
    ax, fig = plt.subplots()
    plt.plot(abs(ψex)**2, 'r')
    plt.suptitle('Exciton')
    plt.savefig(f'./InitialStates/Photonabswf_E0={param.E0 / param.eV:.2f}_dE={int(param.dE / param.eV * 1000)}.png')
    ax, fig = plt.subplots()
    plt.plot(abs(np.fft.ifft(Cik[1,:], norm='ortho'))**2, 'r')
    plt.suptitle('Phonon')
    plt.savefig(f'./InitialStates/Excitonabswf_E0={param.E0 / param.eV:.2f}_dE={int(param.dE / param.eV * 1000)}.png')
    return aFull,  c
def initElectronic(param, ntry = 100000, OPT = True, c = 0, a = 0):
    if OPT:
        a, c = initElectronicOPT(param, ntry)

        np.save(f'./InitialStates/InitGentor_E0={param.E0 / param.eV:.2f}_dE={int(param.dE / param.eV * 1000)}.npy', a)

    nl = param.Nlayer
    _, U = Epol(param)
    
    Cik = np.einsum('ik, k -> ik', U, a) 
    ψ = Cik.flatten()
    
    ψnew = ψ * 0.0    
    ψnew[: param.Nsite] = np.fft.ifft(ψ[:param.Nsite], norm='ortho')
    ψnew[param.Nsite:] = ψ[param.Nsite:]
    # expand to multilayer
    sinkm = np.sin(param.kz * ((param.Rlz * param.az) + param.Lz/2))

    ψml = np.zeros(((nl + 1) * param.Nsite), dtype='complex128')
    for i in range(nl):
        ψml[i * param.Nsite: (i+1) * param.Nsite] =  (sinkm[i]/param.NormN) * ψnew[:param.Nsite] 
    ψml[nl * param.Nsite:] = ψnew[param.Nsite:]  
    return ψml, c

def initstategen(parameters, dat, initState = 0):
    initype = parameters.initype
    Nsite = parameters.Nsite
    Nlayer = parameters.Nlayer
    if initype == 1:
        E0 = parameters.E0
        dE = parameters.dE
        eV = parameters.eV
        ntry_ = parameters.ntry
        print("--------------- \n Generator excits\n ---------------")
        data = np.load(f'./InitialStates/InitGentor_E0={E0 / eV:.2f}_dE={int(dE / eV * 1000)}.npy')
        cfull, _  = initElectronic(parameters, ntry = ntry_, OPT = False, a = data) 
        c = np.zeros(Nsite*Nlayer + parameters.N_Pht, dtype=complex)
        c[: Nsite * Nlayer] = (cfull[ : Nsite * Nlayer])
        c[Nsite * Nlayer:] = (cfull[Nsite * Nlayer:])[parameters.mask]
        #np.save(f'./InitialStates/InitState_Nlayer={Nlayer}_E0={E0 / eV:.2f}_dE={int(dE / eV * 1000)}.npy', c)
        fig, ax = plt.subplots()
        plt.plot(abs(c[: parameters.Nsite * parameters.Nlayer])**2)
        plt.savefig(f'./InitialStates/wfexciton_E0={E0 / eV:.2f}_dE={int(dE / eV * 1000)}.png')
    print("Exciton population: ", sum(abs(c[:Nsite * Nlayer])**2))
    print("Photon population: ", sum(abs(c[Nsite * Nlayer:])**2))
    print("c size = ", len(c))
    #print("shapes: ", (dat.Hij).shape, (dat.Hij0).shape)
    #print("State energy: ", np.conjugate(c.T) @ (np.diag(dat.Hij) + dat.Hij0) @ c)
    print("c normalization = ", sum(abs(c)**2))
    print("max(abs(c)): ", max(abs(c)))
    if max(abs(c))==0 or max(abs(c))==float('nan'):
        c[initState] = 1
        print("No state where found")
        exit()
    return c
def BlocksED(parameters):
    Nsite = parameters.Nsite
    ω0 = parameters.ω0
    ωk = parameters.ωk
    εk = parameters.εk
    g = parameters.g
    E2s = []
    V2s = []
    for n in range(Nsite):
        H2 = np.zeros((2,2), dtype=complex)
        H2[0,0] = εk[n]
        H2[1,1] = ωk[n]
        H2[0,1], H2[1,0] = np.sqrt(ω0/ωk[n]) * g ,   np.sqrt(ω0/ωk[n]) * g
        E2,V2 = np.linalg.eigh(H2)
        E2s.append(E2)
        V2s.append(V2)
    return E2s, V2s
    

def Uγ(Ψ, R, param, dt):# done only to the excitons in real space, only this part was modified
    ϵ0 = param.ϵ0  - 1j * param.Γ/2 +param.γ*R
    ϵ0+=(param.Nex-1)*(param.U)*(np.abs(Ψ[:param.Nsite])**2)
    Ψ[:param.Nsite] = Ψ[:param.Nsite] * np.exp(-1j * (ϵ0 * dt))#includes cavity loss and phonon coupling and self energy of the excitons, extra inclusion is for GP
    return Ψ
 
def Uk(Ψ, param, dt):
    matter = param.Nsite #matter states=Nsites
    dim = param.Nsite + param.N_Pht
    Ψ_layers = Ψ[:matter] * 1.0
    Ψfft = np.fft.fft(Ψ_layers,norm='ortho')
    Ψ[:matter] = Ψfft.flatten()
    k = np.fft.fftfreq(param.Nsite, d= 1/param.Nsite)
    Ek = (-2) * param.τ * np.cos((2 * np.pi * k)/param.Nsite)
    Ψ[:matter] *= np.exp(-1j * Ek * dt)#Ek is the energy of the kth photonic mode, by name, but, here , it is an array of eenrgies of all k modes.
    Ψ[matter:] *= np.exp(-1j * param.ωk * dt)
    ψ_m = Ψ[:matter] *1.0
    ψ_pi =Ψ[matter:]*1.0
    Ψnl = ψ_m
    Ψr  = np.fft.ifft(Ψnl, norm='ortho')
    Ψr = Ψr.flatten()
    ψ_pi = np.fft.ifft(ψ_pi, norm='ortho')#do not use axis =1 when you have single layer, else it will give error
    Ψr = np.concatenate((Ψr, ψ_pi))
    Ψr = Ψr.flatten()
    return Ψr
"""def fill(Ψ, param, dt):
    ar=np.zeros(param.N_Pht) + 0j
    ωk = param.ωk
    for i in range(len(ωk)):
        ar[i]= np.exp(-1j * ωk[i] * dt)
    return ar  """  
         
 
def Uc(Ψ, param, dt):# exciton-photon, coupling 
    Lz = param.Lz
    Nx = param.Nsite
    Np = param.N_Pht
    sinRπ_Ly =  1
    eta = param.g
    Srs = np.tile(sinRπ_Ly, (param.Nsite,1))
    Nn = (np.sum((Srs**2), axis=1))
    Srs = np.einsum("nl, n -> nl", Srs, 1/np.sqrt(Nn))
    Ψexi = np.reshape(Ψ[:param.Nsite] *1.0, (param.Nsite, 1))
    Ψex =  np.sum((Srs*Ψexi))
    Ψex =  Ψex.flatten()
    Ψph =  Ψ[param.Nsite:]  * 1.0
    Ψph =  Ψph.flatten()
    Ep  =     eta
    Em  = -   eta
    Ψp =  (np.exp(-1j * Ep * dt) * (1/np.sqrt(2)*Ψex + 1/np.sqrt(2)*Ψph))
    Ψm =  (np.exp(-1j * Em * dt) * (1/np.sqrt(2)*Ψex - 1/np.sqrt(2)*Ψph))
    Ψex_ = 1/np.sqrt(2) * (Ψp + Ψm)
    Ψph_ = 1/np.sqrt(2) * (Ψp - Ψm)
    δΨex = Ψex_ - Ψex
    Ψex_nl = np.einsum("nl,n->nl", Srs, δΨex)
    δΨc = Ψex_nl.flatten()
    Ψf = np.zeros(Nx+Np)  + 0j
    Ψf[0:Nx] = Ψ[0:Nx] * 1.0 + δΨc
    Ψph_ = np.fft.ifft(Ψph_ * 1.0, norm='ortho')    
    Ψf[Nx:] = Ψph_
    Ψf = Ψf.flatten()
    return Ψf
def propagateCi(parameters, dat, ci, dt):
    ci = ci * 1.0 + 0j     
    ct_trot = Uγ(ci, dat.R, parameters, dt/2) * 1.0     
    ct_trot = Uk(ct_trot, parameters, dt) * 1.0
    ct_trot = Uc(ct_trot, parameters, dt) * 1.0
    ct_trot = Uγ(ct_trot, dat.R, parameters, dt/2) * 1.0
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
    dat.ck =  dat.ck * 0.0
    EStep = int(par.dtN/par.dtE)
    dtE = par.dtN/EStep

    # half electronic evolution
    for t in range(int(np.floor(EStep/2))):
        ci = propagateCi(par, dat, ci, dtE)  
    ci /= np.sum(ci.conjugate()*ci) 
    dat.ci = ci * 1.0 

    # ======= Nuclear Block ==================================
    dat.R += v * par.dtN + 0.5 * F1 * par.dtN ** 2 / par.M
    
    #------ Do QM ----------------
    dat.Hij  = par.Hel(dat.R) + 0j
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
    ci /= np.sum(ci.conjugate()*ci) # to ensure normalization 
    dat.ci = ci * 1.0 

    return dat
#@jit(nopython=False)

"""def Force(γ, dH0, ci):
    F = -dH0  
    ndof = len(dH0)
    F -= γ * (ci.conj() * ci).real[:ndof]
    return F """

def VelVer(dat) : 
    par =  dat.param
    v = dat.P/par.M
    F1 = dat.F1 
    # electronic wavefunction
    ci = dat.ci * 1.0
    dat.ck =  dat.ck * 0.0
    EStep = int(par.dtN/par.dtE)
    dtE = par.dtN/EStep
    # half electronic evolution
    for t in range(int(np.floor(EStep/2))):
        dat.ck[t] = ci[par.initState]
        ci = propagateCi(par, dat, ci, dtE) 
    dat.ci = ci * 1.0 
    # ======= Nuclear Block ==================================
    dat.R += v * par.dtN + 0.5 * F1 * par.dtN ** 2 / par.M   
    #------ Do QM ----------------    
    dat.Hij  = par.Hel(dat.R)  
    dat.dH0  = par.dHel0(dat.R)
    #-----------------------------
    F2 = Force(dat.dH0, dat.ci,par) # force at t2
    v += 0.5 * (F1 + F2) * par.dtN / par.M
    dat.F1 = F2
    dat.P = v * par.M
    # ======================================================
    # half electronic evolution
    for t in range(int(np.ceil(EStep/2))):
        dat.ck[t + int(np.floor(EStep/2))] = ci[par.initState]
        ci = propagateCi(par, dat, ci, dtE)  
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
    initState = parameters.initState # intial state
    nskip = parameters.nskip
    #---------------------------
    if NSteps%nskip == 0:
        pl = 0
    else :
        pl = 1        
    Esteps = int(parameters.dtN/parameters.dtE)
    rho_ensemble = np.zeros((1 + Nsite * parameters.Nlayer + parameters.N_Pht, NSteps//nskip + pl, NTraj), dtype=complex)

    dat.E2_list, dat.V2_list = BlocksED(parameters)
    
    tinit0 = time.time()
    # Call function to initialize mapping variables
    print("Initial state:", time.time() - tinit0)
    for itraj in range(NTraj):
        seednum = parameters.SEED + itraj + int(time.time() * 0.00001)
        print("Seednum: ", seednum)
        # Trajectory data
        dat.R, dat.P = parameters.initR(seednum)
        dat.ci = initstategen(parameters, dat, initState=0) # np.array([0,1])
        # set propagator
        vv  = VelVer

        #----- Initial QM --------
        dat.Hij  = parameters.Hel(dat.R)  
        #dat.dHij = parameters.dHel(dat.R) 
        dat.dH0  = parameters.dHel0(dat.R)
        dat.F1 = Force(dat.dH0, dat.ci,parameters) # Initial Force
        #----------------------------
        iskip = 0 # please modify
        t0 = time.time()
        dat.ck = np.zeros((Esteps)) + 0j
        for i in range(NSteps): # One trajectory
            dat = vv(dat)
            #------- ESTIMATORS-------------------------------------
            if (i % nskip == 0):
                rho_ensemble[0,iskip, itraj] = i
                cph = fft(dat.ci[Nsite * parameters.Nlayer:], norm = 'ortho')
                rho_ensemble[1:Nsite * parameters.Nlayer+1,iskip, itraj] += np.abs(dat.ci[:Nsite * parameters.Nlayer])**2 
                rho_ensemble[Nsite *parameters.Nlayer+1:,iskip, itraj] += np.abs(cph)**2 
                iskip += 1
            #-------------------------------------------------------        
        time_taken = time.time()-t0
        print(f"Time taken: {time_taken} seconds")
    return rho_ensemble 