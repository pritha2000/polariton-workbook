import random
 
import matplotlib.pylab as plt
import numpy as np
import scipy as sp
from scipy.sparse import csr_matrix
 
# Model Hamiltonian
class parameters():
    initype = 1 #EW2KGauss = 5 (Gaussian Initial state), Absoption = 4
    amu, ps, cm, Å =  1836.0, 41341.37, 1/0.000004556, 1.8897259885789 # unit conversion factors
    c, π = 137.036, np.pi
    c = c/2.4
    eV = 1/27.2114
    Nsite = 1001 #30001  # Number of sites reduced for tutorial purpose, but should be 30001 for real calculation
    Photoncut = 'full'
    dtN = 50
    dtE = dtN/5
    NSteps =  250 #220#int(0.1 * ps / dtN) # 0.1 ps
    NTraj = 30 # number of initial state sampling
    M = 1.0 # nuclear mass
    nskip = 5
    Nlayer=1
    fname='InitState.npy' #filename for initial state
   
    #-----------------------------------------------
    Nex=1#number of excitons
    U=0.0#interaction energy between excitons
    #-----------------------------------------------
    τ = 0 * 100/cm # Hopping integral contsant for cleane system
    β = 1052.8 # a.u. is 300K is 1052.8
    ω = 360/cm #(K/ms) ** 0.5 # Phonon frequency
    γ = 0 #1.46e-4  #* 2 #1 * 1.1 *((ω)**1.5) * 0.0# 1000/(cm * Å)/ms**0.5
    Γ = 0 # cavity loss
    a = 12 * Å * 30 # artificial size increase of lattice constant to reduce the number of sites
    az = 40 * Å  
    ϵ0 = 3.2 * eV
    mz = 1 # which photonic mode -- primary
    ######## Cavity and Fourier parameters
    Lz = 1000 * Å # 0.01 * Nsite * a * Å
    if Nlayer%2==0:
        Rlz = np.arange(-Nlayer//2,  Nlayer//2) # sites position
    if Nlayer%2==1:
        Rlz = np.arange(-(Nlayer-1)//2, (Nlayer+1)//2)
    kz = mz*(np.pi/Lz)
    g = 2.6 * 1500/cm
    Rn = np.arange(0, Nsite)
    ke =  2 * π * (Rn)/(Nsite*a) # Kpoints
    ω0 = c*kz
    ωk = np.roll( c * np.sqrt((ke - ke[Nsite//2])**2 + (kz)**2), -1 * (Nsite//2))
    NormN = 1
    ##### Finding Phonon cut-off
    εk = ϵ0*np.ones(Nsite)-2*τ*np.cos(ke*a) # Electronic band energies
    diff = (2*((g*NormN)**2)*ω0/ωk)/(2*(ωk-εk)**2) 
    diff_tresh, diff_max = 0.005, max(abs(diff))
    if Photoncut == "full":
        diff[:]=10*diff_tresh + 10
    if Photoncut == "cut":
        diff[:int(Nsite*0.10)] = 20 * diff_max + 10
        diff[-int(Nsite*0.10):] = 20 * diff_max + 10
    mask = diff >= diff_tresh
    N_Pht = ωk[mask].shape[0] # Photon number
    NStates = Nsite + N_Pht # computational basis size
    Emin = 0.5 * ((ϵ0 - 2*τ + ω0) - np.sqrt((ϵ0 - 2*τ - ω0)**2 + 4*((g)**2))) # Minimum energy assuming no tilte and disorder
    initState = Nsite//2 #+ int(N_Pht)????
    ####### Plotting layer in cavity
    plt.plot((Rn - Rn[Nsite//2])*a, Rn*0 + (Lz), 'b', lw = 4)
    plt.plot((Rn - Rn[Nsite//2])*a, Rn*0 , 'b', lw = 4)
    plt.plot((1+Nsite//4)*a*np.sin(kz*np.arange(0, Lz, 1)), np.arange(0, Lz, 1), "r")
    plt.plot((Rn - Rn[Nsite//2])*1.2*a, Rn*0 + (Lz/2), '--b', lw = 2)
    # plt.savefig("Systemsetup.png")
    # print("initial state: ", initState)
    # print("N site = ", Nsite)
    # print("N Photon = ", N_Pht)
    # print("NStates = ", NStates)
    # print("Emin = ", np.round(Emin, 5))
    # print("β = ", β)
    # print("τ = ", np.round(τ, 5))
    # print("ϵ0 = ", np.round(ϵ0 * 27.2114,5))
    # print("g = ", np.round(g * 27.2114, 5), "LM coupling")
    # print("γ = ", np.round(γ,6))
    # print("ω (phonon) = ", np.round(ω * 27.2114, 5))
    # print("ω0 = ", np.round(ω0 * 27.2114,5))
    # print("kz = ", np.round(kz,5))
    # print("mz = ", mz)
    # print("Lz = ", np.round(Lz,2), ", az = ", np.round(az, 2), ", a = ", np.round(a, 2), ", N*a = ", np.round(Nsite*a,2))
    # print("NSteps = ", NSteps)
    # print("NTraj = ", NTraj)
    # print("dtN = ", np.round(dtN,4), ", dtE = ", np.round(dtE,4))
    #parameters for MC initialization of wave function(defined by user)
    E0=2.60 *eV #2.90 eV
    dE=0.025*eV
    ntry=150000
    branch=0
 
 
def dHel0(R):
    ω = parameters.ω
    return  (ω**2) * R
 

def initR(seednum):
    np.random.seed(seednum)
    β  = parameters.β
    ω  = parameters.ω
    N = parameters.Nsite
    sigP = np.sqrt( ω / ( 2 * np.tanh( 0.5*β*ω ) ) )
    sigR = sigP/ω
    Rd = np.zeros((N))
    Pd = np.zeros((N))
    for d in range(N):
        Rd[d] = np.random.normal()*sigR
        Pd[d] = np.random.normal()*sigP
    print("Rd: ", np.round(Rd[:20],3))
    return Rd , Pd


