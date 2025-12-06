import json
import matplotlib.pyplot as plt
import os
from glob import glob

def plot_results_from_dir(results_dir="results/amazon_8workers"):
    js = glob(os.path.join(results_dir, "*.json"))
    data = []
    for j in js:
        with open(j,'r') as f:
            data.append(json.load(f))
    if not data:
        print("No results found in", results_dir); return
    xs = [d['n'] for d in data]
    seq = [d['seq_time'] for d in data]
    par = [d['par_time'] for d in data]
    plt.figure(figsize=(7,5))
    plt.plot(xs, seq, label="sequential", marker='o')
    plt.plot(xs, par, label="parallel", marker='o')
    plt.xlabel("n (vertices)")
    plt.ylabel("time (s)")
    plt.title("MST: sequential vs parallel")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_results_from_dir('results/amazon_8workers')