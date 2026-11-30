# Complete Guide: Filling 1D, 2D & 3D NumPy Arrays (Constants, Ranges, Sequences & Random Distributions)

When building Machine Learning models and Transformers, you constantly create arrays of shape:
- **1D**: `(N,)` — bias vectors, token IDs for one sentence, single token embedding
- **2D**: `(R, C)` — weight matrices `(d_in, d_out)`, attention masks `(T, T)`, embedding tables `(V, D)`
- **3D**: `(B, T, D)` — batched token embeddings and Transformer activations

This guide covers **every way** to fill 1D, 2D, and 3D arrays in NumPy.

---

## 1. Constant Fills: All Zeros, All Ones, or Any Specific Number

> **Syntax Rule:** `zeros`, `ones`, and `full` take a **shape tuple** for 2D/3D (e.g. `np.zeros((2, 3))`), whereas `randn` and `rand` take **separate integers** (e.g. `np.random.randn(2, 3)`).

### All Zeros (`np.zeros`)

```python
import numpy as np

z1 = np.zeros(4)                   # 1D: [0., 0., 0., 0.]
z2 = np.zeros((2, 3))              # 2D: 2x3 matrix of 0.0
z3 = np.zeros((2, 3, 4))           # 3D: (B=2, T=3, D=4) of 0.0

# With explicit dtype (default is float64)
z_f32 = np.zeros((2, 3), dtype=np.float32)
z_int = np.zeros((2, 3), dtype=np.int64)
```

### All Ones (`np.ones`)

```python
o1 = np.ones(4)                    # 1D: [1., 1., 1., 1.] (e.g., LayerNorm gamma)
o2 = np.ones((2, 3))               # 2D: 2x3 matrix of 1.0
o3 = np.ones((2, 3, 4))            # 3D: (2, 3, 4) of 1.0
```

### Any Specific Number `k` (`np.full`)

```python
f1 = np.full(5, 7)                 # 1D: [7, 7, 7, 7, 7]
f2 = np.full((2, 3), 3.14)         # 2D: 2x3 filled with 3.14
f3 = np.full((2, 3, 3), -1e9)      # 3D: (B, T, T) filled with -1e9 (masking)
```

### Matching an Existing Array's Shape (`*_like`)

If you already have an array `x` and want a new array of the **exact same shape and dtype**:

```python
x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

np.zeros_like(x)                   # [[0., 0.], [0., 0.]] (float32)
np.ones_like(x)                    # [[1., 1.], [1., 1.]] (float32)
np.full_like(x, -99.0)             # [[-99., -99.], [-99., -99.]] (float32)
```

> **Warning about `np.empty(shape)`:** `np.empty` allocates memory *without* clearing it, so it contains random leftover garbage values from RAM. Only use it if you immediately overwrite every element.

---

## 2. Special Structured 2D Fills (Identity, Diagonal, Triangular Masks)

```python
# Identity matrix (1s on main diagonal, 0s elsewhere) -> shape (4, 4)
I = np.eye(4)

# Custom diagonal matrix from a 1D vector
D = np.diag([10, 20, 30])          # shape (3, 3)

# Upper-triangular causal mask for Transformers (0 on/below diagonal, -1e9 above)
T = 4
causal_mask = np.triu(np.ones((T, T)), k=1) * -1e9
```

---

## 3. Sequential Values in a User-Stated Range (`arange` & `linspace`)

### `np.arange(start, stop, step)` — Step-Based Sequences

`stop` is **excluded** (just like Python `range`). Combine with `.reshape(...)` for 2D and 3D:

```python
# 1D: integers from 0 to 9
s1 = np.arange(0, 10)              # [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

# 1D: custom start, stop, step
s1_step = np.arange(10, 30, 5)     # [10, 15, 20, 25]

# 2D: 0..11 arranged into 3 rows, 4 cols
s2 = np.arange(12).reshape(3, 4)

# 3D: 0..23 arranged into (B=2, T=3, D=4)
s3 = np.arange(24).reshape(2, 3, 4)
```

### `np.linspace(start, stop, num)` — Count-Based Floats

`stop` is **included**. Useful when you want `num` evenly spaced floats between `start` and `stop`:

```python
# 5 evenly spaced numbers from 0.0 to 1.0 (inclusive)
l1 = np.linspace(0.0, 1.0, 5)      # [0.0, 0.25, 0.5, 0.75, 1.0]

# Reshaped to 2D (2, 3)
l2 = np.linspace(-1.0, 1.0, 6).reshape(2, 3)
```

---

## 4. Random Numbers in a User-Stated Range `[low, high)`

### A. Random Integers in `[low, high)` (`randint` / `rng.integers`)

Great for generating **dummy token IDs**, **random indices**, or **integer test grids**:

```python
# Legacy API
r_int_1d = np.random.randint(0, 100, size=6)          # 1D: 6 ints in [0, 99]
r_int_2d = np.random.randint(1, 10, size=(3, 4))      # 2D: (3, 4) ints in [1, 9]
r_int_3d = np.random.randint(-5, 6, size=(2, 3, 4))   # 3D: (2, 3, 4) ints in [-5, 5]

# Modern recommended API
rng = np.random.default_rng(seed=42)
m_int_2d = rng.integers(0, 100, size=(2, 5))          # (B=2, T=5) token IDs
```

### B. Random Uniform Floats in `[low, high)` (`uniform` & `rand`)

Every number between `low` and `high` is equally likely:

```python
# Uniform in [0.0, 1.0)
u1 = np.random.rand(5)                 # 1D: (5,)
u2 = np.random.rand(3, 4)              # 2D: (3, 4)  (note: unpacked args!)
u3 = np.random.rand(2, 3, 4)           # 3D: (2, 3, 4)

# Uniform in ANY custom range [low, high), e.g., [-0.5, 0.5) or [10.0, 20.0)
u_range_1d = np.random.uniform(-0.5, 0.5, size=5)
u_range_2d = np.random.uniform(10.0, 20.0, size=(3, 4))
u_range_3d = np.random.uniform(-1.0, 1.0, size=(2, 3, 4))

# Modern RNG equivalent
u_modern = rng.uniform(-0.5, 0.5, size=(2, 3, 4))
```

### C. Random Selection from Specific Allowed Values (`choice`)

If you want a matrix filled **only** with values from a specific set (e.g., `[-1, 0, 1]` or `[0, 255]`):

```python
allowed = np.array([-1, 0, 1])

c1 = rng.choice(allowed, size=6)              # 1D: e.g. [1, -1, 0, 0, 1, -1]
c2 = rng.choice(allowed, size=(3, 4))         # 2D: (3, 4)
c3 = rng.choice(allowed, size=(2, 3, 4))      # 3D: (2, 3, 4)

# Weighted probabilities (e.g. 70% 0s, 30% 1s -> sparse mask)
sparse_2d = rng.choice([0, 1], size=(3, 4), p=[0.7, 0.3])
```

---

## 5. Normal (Gaussian) Distribution: `randn` & `normal`

### Standard Normal ($\mu = 0, \sigma = 1$)

Values cluster around `0` (about 68% fall in `[-1, 1]`, 95% in `[-2, 2]`):

```python
n1 = np.random.randn(5)                # 1D: (5,)
n2 = np.random.randn(3, 4)             # 2D: (3, 4)
n3 = np.random.randn(2, 3, 4)          # 3D: (2, 3, 4)

# Modern RNG (takes a tuple!)
n3_modern = rng.standard_normal((2, 3, 4))
```

### Custom Mean $\mu$ and Standard Deviation $\sigma$

Two equivalent ways to get $\mathcal{N}(\mu, \sigma^2)$:

```python
mu, sigma = 5.0, 0.1

# Method 1: Scale and shift standard normal
g1 = mu + sigma * np.random.randn(2, 3, 4)

# Method 2: np.random.normal / rng.normal (cleaner)
g2 = np.random.normal(loc=mu, scale=sigma, size=(2, 3, 4))
g3 = rng.normal(loc=mu, scale=sigma, size=(2, 3, 4))
```

### Why `randn` Is Essential in ML & Transformers

1. **Zero-mean weight initialization**: If weights were all positive (`rand`), layer outputs would grow larger and shift positively at every layer. `randn` keeps activations centered around `0`.
2. **Variance scaling (Xavier / LeCun / GPT init)**:
   - Linear layer `(d_in, d_out)`: `W = np.random.randn(d_in, d_out) / np.sqrt(d_in)` keeps output variance ≈ input variance.
   - GPT-style small init: `W = np.random.randn(d_in, d_out) * 0.02`.
3. **Mimicking LayerNorm outputs**: Normalized Transformer activations have mean `0` and std `1`, so `np.random.randn(B, T, D)` is the most realistic dummy input for testing attention blocks.

---

## 6. Reproducibility: Always Seed Your RNG

| Approach | Example | Notes |
| :--- | :--- | :--- |
| **Modern (Recommended)** | `rng = np.random.default_rng(42)` | Isolated generator; won't interfere with other libraries |
| **Legacy (Global)** | `np.random.seed(42)` | Sets global NumPy RNG state; common in older tutorials |

---

## 7. Quick Cheat Sheet: 1D vs 2D vs 3D

| Goal | 1D `(5,)` | 2D `(3, 4)` | 3D `(2, 3, 4)` |
| :--- | :--- | :--- | :--- |
| **All zeros** | `np.zeros(5)` | `np.zeros((3, 4))` | `np.zeros((2, 3, 4))` |
| **All ones** | `np.ones(5)` | `np.ones((3, 4))` | `np.ones((2, 3, 4))` |
| **Constant `k`** | `np.full(5, k)` | `np.full((3, 4), k)` | `np.full((2, 3, 4), k)` |
| **Sequence `0..N-1`** | `np.arange(5)` | `np.arange(12).reshape(3, 4)` | `np.arange(24).reshape(2, 3, 4)` |
| **Ints in `[a, b)`** | `rng.integers(a, b, 5)` | `rng.integers(a, b, (3, 4))` | `rng.integers(a, b, (2, 3, 4))` |
| **Floats in `[a, b)`** | `rng.uniform(a, b, 5)` | `rng.uniform(a, b, (3, 4))` | `rng.uniform(a, b, (2, 3, 4))` |
| **Pick from list `S`** | `rng.choice(S, 5)` | `rng.choice(S, (3, 4))` | `rng.choice(S, (2, 3, 4))` |
| **Normal `(0, 1)`** | `np.random.randn(5)` | `np.random.randn(3, 4)` | `np.random.randn(2, 3, 4)` |
| **Normal `(mu, sd)`** | `rng.normal(mu, sd, 5)` | `rng.normal(mu, sd, (3, 4))` | `rng.normal(mu, sd, (2, 3, 4))` |
