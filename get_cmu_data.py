"""Download the CMU mocap BVH files used by run_3d.py (sparse git checkout of github.com/una-dinosauria/cmu-mocap)."""
import os
import subprocess

DIRS = ["064", "006", "010", "012", "013", "014", "015", "042", "062", "079", "086", "102", "115", "124", "141", "143"]
if not os.path.isdir("cmu"):
    subprocess.check_call(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                           "https://github.com/una-dinosauria/cmu-mocap.git", "cmu"])
subprocess.check_call(["git", "-C", "cmu", "sparse-checkout", "set", "--no-cone", "/README.md", "/READMEFIRST.txt"]
                      + [f"/data/{d}/" for d in DIRS])
print("CMU data ready in cmu/data")
