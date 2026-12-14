"""Download the MNIST dataset (original IDX .gz files, ~11 MB) into data/."""
import os
import urllib.request

BASE = "https://raw.githubusercontent.com/fgnt/mnist/master/"
FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]

os.makedirs("data", exist_ok=True)
for name in FILES:
    dest = os.path.join("data", name)
    if os.path.exists(dest):
        print(f"already have {name}")
        continue
    print(f"downloading {name} ...")
    urllib.request.urlretrieve(BASE + name, dest)
print("Done. MNIST is in data/")
