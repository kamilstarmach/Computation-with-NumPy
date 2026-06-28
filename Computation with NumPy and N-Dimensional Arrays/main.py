import numpy as np
import time
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)

print("=" * 60)
print("NumPy N-Dimensional Computation Project")
print("=" * 60)

# -------------------------
# 1. Creating ND Arrays
# -------------------------

array_1d = np.arange(1000)
array_2d = np.random.rand(500, 500)
array_3d = np.random.rand(50, 50, 50)

print("\nArray shapes:")
print(array_1d.shape, array_2d.shape, array_3d.shape)

# -------------------------
# 2. Broadcasting Example
# -------------------------

a = np.array([[1, 2, 3],
              [4, 5, 6]])

b = np.array([10, 20, 30])

broadcast_result = a + b

print("\nBroadcasting result:")
print(broadcast_result)

# -------------------------
# 3. Matrix Multiplication
# -------------------------

A = np.random.rand(300, 300)
B = np.random.rand(300, 300)

start = time.time()
C = np.dot(A, B)
numpy_time = time.time() - start

print(f"\nNumPy matrix multiplication time: {numpy_time:.5f}s")

# -------------------------
# 4. Pure Python vs NumPy Benchmark
# -------------------------

size = 5000000

list_a = list(range(size))
list_b = list(range(size))

start = time.time()
python_result = [x + y for x, y in zip(list_a, list_b)]
python_time = time.time() - start

array_a = np.arange(size)
array_b = np.arange(size)

start = time.time()
numpy_result = array_a + array_b
numpy_time2 = time.time() - start

print("\nPerformance comparison:")
print(f"Python loop: {python_time:.5f}s")
print(f"NumPy vectorized: {numpy_time2:.5f}s")

# -------------------------
# 5. Heatmap Simulation Data
# -------------------------

data = np.random.rand(20, 20)

plt.figure(figsize=(6,5))
plt.imshow(data, cmap="viridis")
plt.colorbar()
plt.title("Random Matrix Heatmap")

plt.tight_layout()
plt.savefig(OUTPUT / "heatmap_matrix.png")
plt.close()

# -------------------------
# 6. Scientific Simulation (Random Walk)
# -------------------------

steps = 1000
walks = 500

random_steps = np.random.choice([-1, 1], size=(walks, steps))
simulation = np.cumsum(random_steps, axis=1)

np.save(OUTPUT / "simulation_result.npy", simulation)

# -------------------------
# 7. Performance Visualization
# -------------------------

labels = ["Python Loop", "NumPy Vectorized"]
times = [python_time, numpy_time2]

plt.figure(figsize=(6,4))
plt.bar(labels, times)

plt.title("Performance Comparison")
plt.ylabel("Time (seconds)")

plt.tight_layout()
plt.savefig(OUTPUT / "performance_comparison.png")
plt.close()

print("\nAll computations complete!")


