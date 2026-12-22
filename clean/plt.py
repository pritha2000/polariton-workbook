#!/sw/eb/sw/Anaconda3/2024.02-1/bin/python

##NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=PLOTTING        #Set the job name to "JobExample1"
#SBATCH --time=00:30:00         #Set the wall clock limit to 4hr and 30min
#SBATCH --ntasks=1               #Request 1 task
#SBATCH --mem=2560M                   
#SBATCH --output=output/out.%j            

import os,sys
import glob
import numpy as np
import matplotlib.pyplot as plt


def getInput(input,key):
    try:
        txt = [i for i in input if i.find(key)!=-1][0].split("=")[1].split("#", 1)[0].replace("\n","")
    except:
        txt = ""
    return txt.replace(" ","")
    
inputtxt = open(f'input.txt', 'r').readlines()
model_ =  getInput(inputtxt,"Model")
method_ = getInput(inputtxt,"Method").split("-")
try:    
    fname = f"{method_[0]}-{method_[1]}-{model_}.txt"
    fname_2=f"kspace_.txt"
except:
    fname = f"{method_[0]}-{model_}.txt"
    fname_2=f"kspace_.txt"
sys.path.append(os.popen("pwd").read().replace("\n","")+"/Model")
exec(f"from {model_} import parameters")
param = parameters()
#---------------------------------------------
plt.cla()
dat=np.loadtxt(fname,dtype='complex')
plt.imshow(np.abs(dat.T[:,1:param.Nsite]),aspect='auto', clim = (0, 0.0001))
plt.show()
plt.savefig("wavefront.png")

#----------------------------------------------  
#Now in k-space
plt.cla()
dat=np.loadtxt(fname_2,dtype='complex')
plt.imshow(np.abs(dat.T[:,1:param.Nsite]),aspect='auto', clim = (0, 0.00001))
plt.show()
plt.savefig("wavefront_2.png")
