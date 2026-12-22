    #!/sw/eb/sw/Anaconda3/2024.02-1/bin/python

#SBATCH --job-name=PLOTTING
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --mem=2560M
#SBATCH --output=output/out.%j

from pathlib import Path
import importlib
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Set False if you have already corrected the FFT conventions
# in split_op_Saeed.py
ORIGINAL_ESTIMATORS = True
ps= 41341.37
N_O = int(sys.argv[1]) #output folder index 


def populations(path, n, momentum):

    data = np.loadtxt(path, dtype=complex, ndmin=2)

    width = 1 + 2*n #sizee of the population array (time + exciton + photon)

    # Identify orientation of the stored population array
    if data.shape[0] == width:
        data = data.T

    elif data.shape[1] != width:
        raise ValueError( f"{path}: expected time plus {2*n} populations, got {data.shape}")

    if not np.isfinite(data).all() or np.max(abs(data.imag)) > 1e-10:
        raise ValueError(f"{path}: expected finite real populations")

    # Extract time, excitonic and photonic populations
    time = data[:, 0].real/ps 
    ex = data[:, 1:n+1].real
    ph = data[:, n+1:].real

    # Correct FFT conventions in the original propagation code
    if ORIGINAL_ESTIMATORS:

        reverse = (-np.arange(n)) % n

        if momentum:
            ex = ex[:, reverse]
        else:
            ph = ph[:, reverse]

    # Total exciton + photon population
    total = ex + ph
    # Center momentum distribution around k = 0
    if momentum:
        total = np.fft.fftshift(total, axes=1)

    return time, total

def plot(path, output, n, momentum):

    time, total = populations(path, n, momentum)

    # Check population conservation
    norm = total.sum(axis=1)

    print(f"{path}: total population range " f"{norm.min():.8g} to {norm.max():.8g}")

    x = np.arange(n) - (n//2 if momentum else 0)

    fig, ax = plt.subplots(figsize=(6, 6))

    img = ax.imshow(
        total,
        aspect="auto",
        origin="upper",
        interpolation="nearest",
        cmap="inferno",
        vmin=0,
        extent=[x[0], x[-1], time[-1], time[0]]
    )

    ax.set_xlabel(
        "Momentum index" if momentum else "Site index"
    )

    ax.set_ylabel("Time (ps)")
    ax.set_ylim(0.25, time[0]) # hard coded to zoom in on the first 0.25 ps of the simulation

    fig.colorbar(img, ax=ax, label="Population")

    plt.tight_layout()
    plt.savefig(output, dpi=300)
    plt.close(fig)

def main():

    # Read input.txt
    settings = {}

    for line in Path("input.txt").read_text().splitlines():

        key, sep, value = line.partition("#")[0].partition("=")

        if sep:
            settings[key.strip().lstrip("$")] = value.strip()

    model = settings["Model"]
    method = "-".join(settings["Method"].split("-")[:2])

    # Import model parameters
    sys.path.insert(0, str(Path("Model").resolve()))

    param = importlib.import_module(model).parameters()

    plt.close("all")

    n = int(settings.get("Nsite", param.Nsite))

    if param.Nlayer != 1 or param.N_Pht != n:
        raise ValueError("Requires one layer and one photon mode per site.")

    # ---------------------------------------------
    # Real-space total population
    # ---------------------------------------------

    plot(f"output_{N_O}/{method}-{model}.txt",f"plot_space_{N_O}.png",n,False)
    print(f"Saved plot_space_{N_O}.png")

    # ---------------------------------------------
    # Momentum-space total population
    # ---------------------------------------------

    kpath = Path(f"output_{N_O}/{method}-{model}-k.txt")
    plot( kpath, f"plot_k_{N_O}.png",n, True)
    print(f"Saved plot_k_{N_O}.png")


if __name__ == "__main__":
    main()