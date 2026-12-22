import os,sys 
import shutil
from pathlib import Path

# Locate clean directory
ROOT = Path(__file__).resolve().parent
WORKDIR = ROOT / "clean"

# Switch working directory
os.chdir(WORKDIR)

# Import model parameters
sys.path.insert(0, str(WORKDIR / "Model"))


def getInput(input,key):
    try:
        txt = [i for i in input if i.find(key)!=-1][0].split("=")[1].split("#", 1)[0].replace("\n","")
    except:
        txt = ""
    return txt.replace(" ","")


try:
    inputfile =  sys.argv[1]
    input = open(inputfile, 'r').readlines()
except:
    inputfile =  "input.txt"
    input = open(inputfile, 'r').readlines()

print(f"Reading {inputfile}")


# System
system = getInput(input, "System")
model = getInput(input, "Model")

# Automatically create a new output directory
i = 1

while True:
    fold = f"../output_{i}"

    try:
        os.mkdir(fold)
        break
    except FileExistsError:
        i += 1

print(f"Saving simulation results in {fold}")

# Save simulation parameters for reproducibility
shutil.copy2(inputfile, fold)
shutil.copy2(f"Model/{model}.py", fold)
# SLURM
if system == "slurm" or system == "htcondor":
    print (f"Running jobs in a {system}")
    model = getInput(input,"Model")
    exec(f"from {model} import parameters")
    ntraj = parameters.NTraj 

    ncpus     = int(getInput(input,"Cpus"))
    totalTraj = ntraj * ncpus
    print(f"Using {ncpus} CPUs")
    print("-"*20, "Default Parameters", "-"*20)
    print(f"Total Number of Trajectories = {totalTraj}")
    print(f"Trajectories per CPU         = {ntraj}")

    print("-"*50)
    parameters = [i for i in input if i.split("#")[0].split("=")[0].find("$") !=- 1]
    for p in parameters:
        print(f"Overriding parameters: {p.split('=')[0].split('$')[1]} = {p.split('=')[1].split('#')[0]}")
    print("-"*50)
    
    if system == "slurm":
        for i in range(ncpus):
            os.system(f"sbatch serial.py {inputfile} {fold} {i}")
    if system == "htcondor":
        
        os.system(f"condor_submit condor.sub input={inputfile} outFold={fold} -queue {ncpus}")

# PC
else:
    print ("Running jobs in your local machine (like a PC)")
    # Some messages 
    model = getInput(input,"Model")
    exec(f"from {model} import parameters")
    ntraj = parameters.NTraj 
    print("-"*50)
    print(f"Total Number of Trajectories = {ntraj}")
    print("-"*50)
    os.system(f"python3 serial.py {inputfile} {fold}")