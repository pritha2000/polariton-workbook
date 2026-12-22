 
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


def Uγ(Ψ, R, param, dt):# done only to the excitons in real space, only this part was modified
    ϵ0  =  param.ϵ0  - 1j * param.Γ/2 + param.γ * R
    ϵ0 += (param.Nex-1)*(param.U)*(np.abs(Ψ[:param.Nsite])**2)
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
    ψ_pi = np.fft.ifft(ψ_pi, norm='ortho')#do not use axis =1 when you have single layer, else it will give error as it means layer axis.
    Ψr = np.concatenate((Ψr, ψ_pi))
    Ψr = Ψr.flatten()
    return Ψr

         
 
def Uc(Ψ, param, dt):# exciton-photon, coupling 

    Nx = param.Nsite
    eta = param.g

    Ψex =  Ψ[:param.Nsite].flatten() * 1.0
    Ψph =  Ψ[param.Nsite:].flatten() * 1.0

    Ψp =  (np.exp(-1j * eta * dt) * (Ψex +Ψph)/2**0.5)
    Ψm =  (np.exp(+1j * eta * dt) * (Ψex -Ψph)/2**0.5)
    Ψex_ = 1/np.sqrt(2) * (Ψp + Ψm)
    Ψph_ = 1/np.sqrt(2) * (Ψp - Ψm)
     
    Ψf = Ψ * 0.0
    Ψf[:Nx] = Ψex_
    Ψf[Nx:] = np.fft.fft(Ψph_, norm='ortho') #Ψph_
    Ψf = Ψf.flatten()
    return Ψf


def propagateCi(parameters, dat, ci, dt):
    ci = ci * 1.0 + 0j     
    ci = Uγ(ci * 1.0, dat.R, parameters, dt/2)   
    ci = Uk(ci * 1.0, parameters, dt)  
    ci = Uc(ci * 1.0, parameters, dt)  
    ci = Uγ(ci * 1.0, dat.R, parameters, dt/2)  
    return ci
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
        dat.R, dat.P = parameters.initR(seednum)
        dat.ci = initElectronic(parameters.fname) # np.array([0,1])
        # set propagator
        vv  = VelVer

        #----- Initial QM --------
        #dat.dHij = parameters.dHel(dat.R) 
        dat.dH0  = parameters.dHel0(dat.R)
        dat.F1 = Force(dat.dH0, dat.ci,parameters) # Initial Force
        #----------------------------
        iskip = 0 # please modify
        t0 = time.time()
        for i in range(NSteps): # One trajectory
            dat = vv(dat)
            #------- ESTIMATORS-------------------------------------
            if (i % nskip == 0):
                rho_ensemble[0,iskip] = i
                cph = fft(dat.ci[Nsite * parameters.Nlayer:], norm = 'ortho')
                rho_ensemble[1:Nsite * parameters.Nlayer+1,iskip] += np.abs(dat.ci[:Nsite * parameters.Nlayer])**2 
                rho_ensemble[Nsite *parameters.Nlayer+1:,iskip] += np.abs(cph)**2 
                iskip += 1
            #-------------------------------------------------------        
        time_taken = time.time()-t0
        print(f"Time taken: {time_taken} seconds")
    return rho_ensemble 