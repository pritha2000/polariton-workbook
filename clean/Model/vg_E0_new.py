#!/sw/eb/sw/Anaconda3/2024.02-1/bin/python

##NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=AVG         #Set the job name to "JobExample1"
#SBATCH --time=02:30:00         #Set the wall clock limit to 4hr and 30min
#SBATCH --ntasks=1               #Request 1 task
#SBATCH --mem=2560M                   
#SBATCH --output=output/out.%j            


import os,sys
import glob
import numpy as np
import matplotlib.pyplot as plt
from polaritonmod import parameters

param = parameters()

NSites = param.Nsite
a = param.a 
eV = 27.2114

def get_pos(pii,thresh):# returns wavefront position at every time step
  """
  pii is a 1D array
  """
  pos=0
  cu_sum=np.cumsum(pii[:NSites] + pii[NSites:])
  for i in range(len(pii)):
    if (cu_sum[i]>=thresh):# >= not == as it might not match the actual thresh value but be slightly greater
       pos=i
       break
  return pos

def get_wfpos(pii,thresh=0.02):
  time=pii[:,0]  
  ar_wfront_pos=np.zeros(len(time))
  #print(time)
  for t in range(len(time)):

    pos_t=get_pos(pii[t,1:],thresh)

    ar_wfront_pos[t]=pos_t * a /10 / 1000 / param.Å


  return ar_wfront_pos


def get_grp_velocity(dat):
   dat2=dat
   wfpos=get_wfpos(dat2.T,0.02)
   time=dat2.T[:,0] 
   #cutoff 20 percent 
   cutoff1=int(0.05*(len(wfpos)))
   cutoff2=int(0.8*(len(wfpos)))

   slope, intercept = np.polyfit(time[cutoff1:cutoff2] / 41351, wfpos[cutoff1:cutoff2], 1)

   yfit = (intercept + slope*time[cutoff1:cutoff2]/41351)
   yreal = wfpos[cutoff1:cutoff2]
   t = time[cutoff1:cutoff2]/41351 
   err=np.average(np.abs((yfit - yreal)/t))/np.abs(slope) #relative error
   print(err)
   plt.cla()
   plt.title(f"error: {err}")
   plt.plot(time/41350, wfpos,c='black')
   plt.plot(time/41350, intercept + slope*time/41351)

   plt.show()
   plt.savefig(f"wavefront_position_vs_time.png")
   #os.system("code wavefront_position.png")
   return np.array([np.abs(slope),err])


get_grp_velocity(np.loadtxt(f"../output/split_op_Saeed-polaritonmod.txt"))


