import shutil
import subprocess
import sys

print("Python:", sys.version)
print("MPI executable:", shutil.which("mpiexec"))

try:
    from mpi4py import MPI
    print("MPI library:", MPI.Get_library_version())

    result = subprocess.run(
        ["mpiexec", "-n", "4", sys.executable, "-c",
         "from mpi4py import MPI; print('Rank:', MPI.COMM_WORLD.Get_rank())"],
        capture_output=True,
        text=True,
        timeout=60
    )

    print("Return code:", result.returncode)
    print("Output:", result.stdout)
    print("Error:", result.stderr)

except Exception as e:
    print("MPI ERROR:", repr(e))
