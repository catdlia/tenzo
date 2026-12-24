import pathlib, subprocess
def git_show(spec): return subprocess.run(["git", "-C", str(pathlib.Path(__file__).resolve().parent), "show", spec], capture_output=True, text=True, check=True).stdout
