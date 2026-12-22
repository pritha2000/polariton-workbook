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
main_folder=sys.argv[1]
output_folders = glob.glob(f"{main_folder}/E0*")
sys.path.append(output_folders[0]+ "/Model")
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
   plt.savefig(f"wavefront_position.png")
   #os.system("code wavefront_position.png")
   return np.array([np.abs(slope),err])

fob = open(f"{main_folder}/vg_E0.txt","w")
print("______\n")
print("\n".join([i.split("/")[-1] for i in output_folders]))
print("______\n")

cwd = os.getcwd()
E0s, vgs = [], []
for folder in output_folders:
    #try:
      os.chdir(folder)
      dat=np.loadtxt("split_op_Saeed-polaritonmod.txt",dtype='complex').real
      vg=get_grp_velocity(dat)[0]
      err=get_grp_velocity(dat)[1]
      #print(err)
      E0= float(folder.split("=")[-1])
      
      fob.write(f"{E0 * 27.2114} {vg} {err}\n")
      E0s.append(E0* 27.2114)
      vgs.append(vg)
     #except:
     #print(f"Error in {folder.split('/')[-1]}")
      os.chdir(cwd)

plt.cla()
plt.scatter(E0s, vgs, c='black')
plt.show()
plt.savefig(f"{main_folder}/vg_E0.pdf")
fob.close()


for folder in output_folders:#plt.py already does that through, this part is redundant
  os.chdir(folder)
  try:
    plt.cla()
    dat=np.loadtxt("split_op_Saeed-polaritonmod.txt",dtype='complex')
    plt.imshow(np.abs(dat.T[:,1:param.Nsite]),aspect='auto', clim = (0, 0.0001))
    plt.show()
    plt.savefig("wavefront.png")
  except:
    print(f"Error in {folder.split('/')[-1]}")
  os.chdir(cwd)

   