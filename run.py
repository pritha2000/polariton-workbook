from pathlib import Path
import shutil
import subprocess
import sys

# ---------------------------------------------
# Directory setup
# ---------------------------------------------

ROOT = Path(__file__).resolve().parent
CLEAN = ROOT / "clean"


def main():

    # ---------------------------------------------
    # Read input file
    # ---------------------------------------------

    if len(sys.argv) > 2:
        raise SystemExit("Usage: python3 run.py [input.txt]")

    source = CLEAN / "input.txt"

    if len(sys.argv) == 2:
        arg = Path(sys.argv[1]).expanduser()
        source = arg.resolve() if arg.is_file() else CLEAN / arg

    settings = {}

    for line in source.read_text().splitlines():

        key, sep, value = line.partition("#")[0].partition("=")

        if sep:
            settings[key.strip()] = value.strip()

    system = settings.get("System", "pc").lower()
    model = settings["Model"]
    method = settings["Method"].split("-")[0]

    model_file = CLEAN / "Model" / f"{model}.py"

    # ---------------------------------------------
    # Check required files
    # ---------------------------------------------

    required = [
        CLEAN / "serial.py",
        model_file,
        CLEAN / "Method" / f"{method}.py"
    ]

    if system in ("slurm", "htcondor"):

        cpus = int(settings["Cpus"])

        if cpus < 1:
            raise ValueError("Cpus must be positive")

    if system == "htcondor":
        required.append(CLEAN / "condor.sub")

    for path in required:

        if not path.is_file():
            raise FileNotFoundError(path)

    # ---------------------------------------------
    # Automatically create new output directory
    # ---------------------------------------------

    i = 1

    while True:

        folder = ROOT / f"output_{i}"

        try:
            folder.mkdir()
            break

        except FileExistsError:
            i += 1

    # ---------------------------------------------
    # Save simulation parameters
    # ---------------------------------------------

    shutil.copy2(source, folder / "input.txt")
    shutil.copy2(model_file, folder)

    print(f"Reading {source}", flush=True)
    print(f"Saving results in {folder}", flush=True)

    # Paths relative to clean/
    fold = f"../{folder.name}"
    inputfile = f"{fold}/input.txt"

    # ---------------------------------------------
    # Execute commands from inside clean/
    # ---------------------------------------------

    def launch(*args):
        subprocess.run(args, cwd=CLEAN, check=True)

    # ---------------------------------------------
    # SLURM
    # ---------------------------------------------

    if system == "slurm":

        for worker in range(cpus):

            launch(
                "sbatch",
                f"--output={fold}/out.%j",
                "serial.py",
                inputfile,
                fold,
                str(worker)
            )

    # ---------------------------------------------
    # HTCondor
    # ---------------------------------------------

    elif system == "htcondor":

        launch(
            "condor_submit",
            "condor.sub",
            f"input={inputfile}",
            f"outFold={fold}",
            "-queue",
            str(cpus)
        )

    # ---------------------------------------------
    # Local PC
    # ---------------------------------------------

    else:

        launch(
            sys.executable,
            "serial.py",
            inputfile,
            fold
        )


if __name__ == "__main__":
    main()