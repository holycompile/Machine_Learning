# Neural Networks from Scratch

**A LeetCode-Style NumPy-First Coding Workbook (Basic to Advanced)**

**Audience & Approach:** Designed for learners who know basic Python and want to understand deep learning by writing real, runnable code. Every neural layer, loss, optimizer, normalizer, and convolution is built from scratch with **NumPy only** (no TensorFlow or PyTorch; `pandas` is introduced only in Level 5 for tabular encoding with `pd.get_dummies`, and `sklearn.datasets` is used solely to load Wine and 8x8 Handwritten Digits). Every single output in this workbook was captured directly by executing the solution in Python 3.13.

## Workbook Roadmap (28 Problems Across 6 Progressive Levels)

| Level | Focus | Problems | Core Outcome |
| :--- | :--- | :--- | :--- |
| Level 1 | NumPy Basics | Problems 1 – 4 | Shapes, views vs copies, broadcasting, `@` / `np.dot`, `np.where` |
| Level 2 | Single Neuron | Problems 5 – 9 | Sigmoid/ReLU/Tanh, MSE & BCE loss, single-neuron gradient descent |
| Level 3 | Multi-Layer Network & Backprop | Problems 10 – 15 | Chain rule, stable Softmax, gradient check, solving XOR |
| Level 4 | First Project | Problems 16 – 19 | Leakage-free scaling, mini-batches, modular `SequentialMLP`, Two-Moons (97.5%) |
| Level 5 | Bigger Projects | Problems 20 – 23 | `pd.get_dummies`, confusion matrix/F1, Wine (100%/97.2%) & 8x8 Digits (96.9%) |
| Level 6 | Advanced Techniques | Problems 24 – 28 | He/Xavier init, Adam, Dropout, BatchNorm forward+backward, Conv2D & ResBlock |

## How to Use & Keep Adding Problems to This Workbook

1. **Solve before peeking:** Read the Concept Note, Function Signature, Constraints, and Examples, then write your function in Python.
2. **Study every Shortcut Card:** Whenever a Python, NumPy, or pandas shortcut appears, inspect its exact return type/shape and the manual `for`-loop version it replaces.
3. **Keep growing this one file:** Scroll to **Appendix B** at the bottom, copy the Problem Template, paste **Problem 29+** right before Appendix A, and run `python render_workbook_pdf.py` to regenerate the PDF anytime.

## Level 1: NumPy Basics

*Master tensor shapes, memory views vs copies, broadcasting, matrix multiplication (`@` / `np.dot`), and vectorized masking without slow Python loops.*

### Problem 1: Tensor Inspector & Safe Batch Slicer
**Difficulty:** Easy | **Level:** Level 1: NumPy Basics

**Concept Note:** Every neural network bug starts with a wrong array shape or accidental in-place edit. In NumPy, slicing an array returns a *view* sharing memory with the original array, whereas `.copy()` makes an independent array. Converting raw Python lists into `float64` NumPy arrays lets you inspect rank (`ndim`), `shape`, `size`, and `dtype` consistently.

**Problem Statement:** Write `inspect_and_slice(data, n_rows, n_cols)` that converts `data` (a nested Python list of numbers) into a `np.float64` NumPy array, records its metadata, and returns an independent top-left slice of shape `(n_rows, n_cols)` along with the metadata dictionary.

**Function Signature:**
```python
def inspect_and_slice(data: list, n_rows: int, n_cols: int) -> tuple[dict, np.ndarray]:
```

**Constraints:**
- `data` is a non-empty 2D rectangular Python list of ints or floats.
- `1 <= n_rows <= len(data)` and `1 <= n_cols <= len(data[0])`.
- Modifying the returned slice must NOT modify the converted source array or `data`.
- Use pure NumPy (`float64` dtype).

**Examples:**
> **Example 1**
> - **Input:** `data = [[1, 2, 3], [4, 5, 6]]`, `n_rows = 2`, `n_cols = 2`
> - **Expected Output:**
> ```text
> meta = {'ndim': 2, 'shape': (2, 3), 'size': 6, 'dtype': 'float64'}
> sliced = array([[1., 2.],
>        [4., 5.]])
> ```

> **Example 2**
> - **Input:** `data = [[10, 20, 30, 40]]`, `n_rows = 1`, `n_cols = 3`
> - **Expected Output:**
> ```text
> meta = {'ndim': 2, 'shape': (1, 4), 'size': 4, 'dtype': 'float64'}
> sliced = array([[10., 20., 30.]])
> ```

**Hints:**
1. Convert `data` using `np.array(data, dtype=np.float64)`.
2. Read `.ndim`, `.shape`, `.size`, and `str(arr.dtype)` into a dictionary.
3. Slice `arr[:n_rows, :n_cols]` and call `.copy()` so it owns its own memory.

**Shortcut Functions Explained (New in This Problem):**
- **`np.array(object, dtype=None, copy=True)`**
  - **What it does:** Creates a dense, typed NumPy `ndarray` from a Python list or nested list.
  - **Arguments:** `object` (sequence/nested list), `dtype` (target data type like `np.float64`), `copy` (bool, default `True`).
  - **Returns (Type & Shape):** `numpy.ndarray` with shape matching the nested dimensions (e.g. `(R, C)`).
  - **Small Example:**
    ```python
    import numpy as np
    arr = np.array([[1, 2], [3, 4]], dtype=np.float64)
    print(type(arr).__name__, arr.shape, arr.dtype, arr.tolist())
    ```
    **Output:**
    ```text
    ndarray (2, 2) float64 [[1.0, 2.0], [3.0, 4.0]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    raw = [[1, 2], [3, 4]]
    manual = [[float(val) for val in row] for row in raw]
    shape = (len(manual), len(manual[0]))
    print(shape, manual)
    ```
- **`arr.copy()`**
  - **What it does:** Allocates a fresh independent copy of an array or slice so mutations do not leak back.
  - **Arguments:** `order='C'` (optional memory layout).
  - **Returns (Type & Shape):** `numpy.ndarray` with identical shape and dtype to the slice.
  - **Small Example:**
    ```python
    import numpy as np
    base = np.array([[10.0, 20.0], [30.0, 40.0]])
    sub = base[:1, :2].copy()
    sub[0, 0] = 999.0
    print('base[0,0]:', base[0, 0], 'sub[0,0]:', sub[0, 0])
    ```
    **Output:**
    ```text
    base[0,0]: 10.0 sub[0,0]: 999.0
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    base_list = [[10.0, 20.0], [30.0, 40.0]]
    sub_list = [[val for val in row[:2]] for row in base_list[:1]]
    sub_list[0][0] = 999.0
    print('base[0,0]:', base_list[0][0], 'sub[0,0]:', sub_list[0][0])
    ```

**Solution:**
```python
import numpy as np

def inspect_and_slice(data: list, n_rows: int, n_cols: int) -> tuple[dict, np.ndarray]:
    arr = np.array(data, dtype=np.float64)
    meta = {
        "ndim": arr.ndim,
        "shape": arr.shape,
        "size": arr.size,
        "dtype": str(arr.dtype),
    }
    sliced = arr[:n_rows, :n_cols].copy()
    return meta, sliced
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1:
meta = {'ndim': 2, 'shape': (2, 3), 'size': 6, 'dtype': 'float64'}
sliced = array([[1., 2.],
       [4., 5.]])

Example 2:
meta = {'ndim': 2, 'shape': (1, 4), 'size': 4, 'dtype': 'float64'}
sliced = array([[10., 20., 30.]])
```

**Explanation of the Output:** In Example 1, `[[1, 2, 3], [4, 5, 6]]` becomes a 2D `float64` matrix with `shape=(2, 3)` and `2 * 3 = 6` elements. Slicing `[:2, :2]` keeps the first 2 rows and first 2 columns, and `.copy()` ensures `sliced` owns separate memory. Example 2 shows a single-row 2D tensor `(1, 4)` sliced down to `(1, 3)`.

---

### Problem 2: Reshaping, Column Mean-Centering & Transposing
**Difficulty:** Easy | **Level:** Level 1: NumPy Basics

**Concept Note:** Neural layers expect 2D batches `(B, D)` where rows are samples and columns are features. Subtracting each column's mean centers features around `0`, using broadcasting from shape `(1, D)` to `(B, D)`. Transposing flips `(B, D)` into `(D, B)`—the exact shape needed in backpropagation.

**Problem Statement:** Write `prepare_batch(flat, B, D)` that reshapes a 1D array `flat` of length `B * D` into `(B, D)`, subtracts the column-wise mean from each feature (centering each column to mean `0.0`), and returns `(centered, centered_T)` where `centered_T` has shape `(D, B)`.

**Function Signature:**
```python
def prepare_batch(flat: np.ndarray, B: int, D: int) -> tuple[np.ndarray, np.ndarray]:
```

**Constraints:**
- `flat` is 1D with `flat.size == B * D` and `B >= 1`, `D >= 1`.
- Column means of `centered` must equal `0.0` within floating-point precision.
- Do not modify `flat` in-place.

**Examples:**
> **Example 1**
> - **Input:** `flat = np.array([1, 2, 3, 4, 5, 6])`, `B = 2`, `D = 3`
> - **Expected Output:**
> ```text
> centered = array([[-1.5, -1.5, -1.5],
>        [ 1.5,  1.5,  1.5]])
> centered_T = array([[-1.5,  1.5],
>        [-1.5,  1.5],
>        [-1.5,  1.5]])
> ```

> **Example 2**
> - **Input:** `flat = np.array([10, 0, 20, 4, 30, 8])`, `B = 3`, `D = 2`
> - **Expected Output:**
> ```text
> centered = array([[-10.,  -4.],
>        [  0.,   0.],
>        [ 10.,   4.]])
> centered_T = array([[-10.,   0.,  10.],
>        [ -4.,   0.,   4.]])
> ```

**Hints:**
1. Convert and reshape with `np.reshape(flat.astype(np.float64), (B, D))`.
2. Compute column means with `np.mean(X, axis=0, keepdims=True)` so its shape is `(1, D)`.
3. Transpose with `centered.T` (or `np.transpose(centered)`).

**Shortcut Functions Explained (New in This Problem):**
- **`np.reshape(a, newshape)`**
  - **What it does:** Changes the shape tuple of an array without changing the order or total count of its elements.
  - **Arguments:** `a` (array_like), `newshape` (tuple of ints, e.g. `(B, D)`; one dimension may be `-1`).
  - **Returns (Type & Shape):** `numpy.ndarray` with shape `newshape`.
  - **Small Example:**
    ```python
    import numpy as np
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    mat = np.reshape(x, (2, 3))
    print(mat.shape, mat.tolist())
    ```
    **Output:**
    ```text
    (2, 3) [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    B, D = 2, 3
    manual = [[x[r * D + c] for c in range(D)] for r in range(B)]
    print((len(manual), len(manual[0])), manual)
    ```
- **`np.mean(a, axis=0, keepdims=True)`**
  - **What it does:** Computes arithmetic mean along `axis=0` (down rows) while keeping the reduced axis as size `1`.
  - **Arguments:** `a` (ndarray), `axis` (`int` or `None`; `0` averages columns), `keepdims` (`bool`; keeps rank `2` as `(1, D)`).
  - **Returns (Type & Shape):** `numpy.ndarray` of shape `(1, D)` when `a` has shape `(B, D)` and `axis=0, keepdims=True`.
  - **Small Example:**
    ```python
    import numpy as np
    X = np.array([[2.0, 10.0], [4.0, 20.0]])
    mu = np.mean(X, axis=0, keepdims=True)
    print(mu.shape, mu.tolist())
    ```
    **Output:**
    ```text
    (1, 2) [[3.0, 15.0]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    X_list = [[2.0, 10.0], [4.0, 20.0]]
    B, D = len(X_list), len(X_list[0])
    mu_manual = [[sum(X_list[r][c] for r in range(B)) / B for c in range(D)]]
    print((1, D), mu_manual)
    ```
- **`arr.T / np.transpose(a)`**
  - **What it does:** Reverses the axes of an array, swapping rows and columns for 2D matrices.
  - **Arguments:** `a` (ndarray), optional `axes` tuple in `np.transpose(a, axes=...)`.
  - **Returns (Type & Shape):** `numpy.ndarray` view with shape `(D, B)` for a `(B, D)` input.
  - **Small Example:**
    ```python
    import numpy as np
    M = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    MT = M.T
    print(MT.shape, MT.tolist())
    ```
    **Output:**
    ```text
    (3, 2) [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    M_list = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    MT_manual = [[M_list[r][c] for r in range(len(M_list))] for c in range(len(M_list[0]))]
    print((len(MT_manual), len(MT_manual[0])), MT_manual)
    ```

**Solution:**
```python
import numpy as np

def prepare_batch(flat: np.ndarray, B: int, D: int) -> tuple[np.ndarray, np.ndarray]:
    X = np.reshape(flat.astype(np.float64), (B, D))
    col_mean = np.mean(X, axis=0, keepdims=True)
    centered = X - col_mean
    centered_T = centered.T
    return centered, centered_T
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1:
centered = array([[-1.5, -1.5, -1.5],
       [ 1.5,  1.5,  1.5]])
centered_T = array([[-1.5,  1.5],
       [-1.5,  1.5],
       [-1.5,  1.5]])

Example 2:
centered = array([[-10.,  -4.],
       [  0.,   0.],
       [ 10.,   4.]])
centered_T = array([[-10.,   0.,  10.],
       [ -4.,   0.,   4.]])
```

**Explanation of the Output:** In Example 1, `[1..6]` reshapes to `[[1, 2, 3], [4, 5, 6]]`. Column means are `[[2.5, 3.5, 4.5]]` (shape `(1, 3)`). NumPy broadcasts `(1, 3)` across both rows of `(2, 3)` to yield `[-1.5, -1.5, -1.5]` and `[+1.5, +1.5, +1.5]`. `.T` flips `(2, 3)` to `(3, 2)`.

---

### Problem 3: Vectorized Dot Product & Batched Linear Transform
**Difficulty:** Easy | **Level:** Level 1: NumPy Basics

**Concept Note:** A dense layer computes a weighted sum for every sample and every output neuron: `Z = X @ W + b`. For a single vector `x` `(D,)` and weights `w` `(D,)`, `np.dot(x, w)` returns one scalar. For a batch `X` `(B, D)` and weight matrix `W` `(D, H)`, `X @ W` computes all `B * H` dot products at once.

**Problem Statement:** Write `linear_transform(X, W, b)` that computes `Z = X @ W + b` for a batch `X` of shape `(B, D)`, weights `W` of shape `(D, H)`, and bias vector `b` of shape `(H,)`, and also returns the dot product of the first sample with the first weight column via `np.dot(X[0], W[:, 0])` as a verification scalar.

**Function Signature:**
```python
def linear_transform(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
```

**Constraints:**
- `X.shape == (B, D)`, `W.shape == (D, H)`, `b.shape == (H,)`.
- Output `Z` must have shape `(B, H)` and dtype `float64`.
- Use `X @ W` for the full batch and `np.dot` for the 1D check.

**Examples:**
> **Example 1**
> - **Input:** `X = [[1, 2], [3, 4]]`, `W = [[2, -1], [0.5, 3]]`, `b = [1.0, -2.0]`
> - **Expected Output:**
> ```text
> Z = array([[4., 3.],
>        [9., 7.]])
> first_dot = 3.0
> ```

> **Example 2**
> - **Input:** `X = [[1, 0, -1]]`, `W = [[2], [5], [3]]`, `b = [0.5]`
> - **Expected Output:**
> ```text
> Z = array([[-0.5]])
> first_dot = -1.0
> ```

**Hints:**
1. Cast arrays to `float64` if needed (`X.astype(np.float64)`).
2. Matrix multiply `X @ W` produces shape `(B, H)`, and `+ b` broadcasts `(H,)` across every row.
3. Cast `np.dot(X[0], W[:, 0])` with `float(...)` to get a clean Python float.

**Shortcut Functions Explained (New in This Problem):**
- **`np.dot(a, b)`**
  - **What it does:** Computes the inner (dot) product of two 1D vectors, or matrix multiplication for 2D arrays.
  - **Arguments:** `a`, `b` (array_like with matching inner dimension `D`).
  - **Returns (Type & Shape):** NumPy scalar (`np.float64` / `np.int64`, shape `()`) for 1D inputs; `ndarray` `(B, H)` for 2D inputs.
  - **Small Example:**
    ```python
    import numpy as np
    x = np.array([1.0, 2.0, 3.0])
    w = np.array([0.5, -1.0, 2.0])
    val = np.dot(x, w)
    print(type(val).__name__, val.shape, val)
    ```
    **Output:**
    ```text
    float64 () 4.5
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    x_l = [1.0, 2.0, 3.0]
    w_l = [0.5, -1.0, 2.0]
    manual_val = 0.0
    for i in range(len(x_l)):
        manual_val += x_l[i] * w_l[i]
    print(manual_val)
    ```
- **`@ operator (np.matmul(a, b))`**
  - **What it does:** Performs matrix multiplication across 2D matrices or batches of matrices `(..., B, D) @ (..., D, H)`.
  - **Arguments:** Left matrix `(B, D)` and right matrix `(D, H)` with matching inner size `D`.
  - **Returns (Type & Shape):** `numpy.ndarray` of shape `(B, H)`.
  - **Small Example:**
    ```python
    import numpy as np
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    W = np.array([[2.0, 0.0], [1.0, -1.0]])
    Z = X @ W
    print(Z.shape, Z.tolist())
    ```
    **Output:**
    ```text
    (2, 2) [[4.0, -2.0], [10.0, -4.0]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    X_l = [[1.0, 2.0], [3.0, 4.0]]
    W_l = [[2.0, 0.0], [1.0, -1.0]]
    Z_manual = [
        [sum(X_l[i][k] * W_l[k][j] for k in range(2)) for j in range(2)]
        for i in range(2)
    ]
    print((len(Z_manual), len(Z_manual[0])), Z_manual)
    ```

**Solution:**
```python
import numpy as np

def linear_transform(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    X_f = X.astype(np.float64)
    W_f = W.astype(np.float64)
    b_f = b.astype(np.float64)
    Z = X_f @ W_f + b_f
    first_dot = float(np.dot(X_f[0], W_f[:, 0]))
    return Z, first_dot
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1:
Z = array([[4., 3.],
       [9., 7.]])
first_dot = 3.0

Example 2:
Z = array([[-0.5]])
first_dot = -1.0
```

**Explanation of the Output:** In Example 1, row 0 `[1, 2]` dotted with column 0 `[2, 0.5]` gives `1*2 + 2*0.5 = 3.0` (`first_dot`). Adding bias `b[0] = 1.0` yields `Z[0, 0] = 4.0`. Column 1 gives `1*(-1) + 2*3 - 2.0 = 3.0`. Row 1 follows the exact same formula simultaneously.

---

### Problem 4: Elementwise Clamping, Masking & Threshold Count
**Difficulty:** Easy | **Level:** Level 1: NumPy Basics

**Concept Note:** Before activating or computing losses, neural networks clamp extreme logits to avoid overflow, zero out negative activations (`ReLU`), and convert scores into binary `0/1` class predictions—all without writing Python `for` loops.

**Problem Statement:** Write `sanitize_and_predict(logits, threshold)` that: (1) clamps `logits` into `[-5.0, 5.0]`, (2) zeroes out any negative clamped values (`relu_vals`), (3) produces integer predictions (`1` where `clamped >= threshold`, else `0`), and (4) returns `(clamped, relu_vals, preds, active_count)` where `active_count` is the Python `int` count of predicted `1`s.

**Function Signature:**
```python
def sanitize_and_predict(logits: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
```

**Constraints:**
- `logits` can be any 1D or 2D float/int NumPy array.
- `preds` must have dtype `int64` (or `int`), and `active_count` must be a Python `int`.
- Do not mutate `logits`.

**Examples:**
> **Example 1**
> - **Input:** `logits = np.array([-8.0, -0.4, 0.5, 7.2])`, `threshold = 0.0`
> - **Expected Output:**
> ```text
> clamped = [-5.0, -0.4, 0.5, 5.0] relu = [0.0, 0.0, 0.5, 5.0] preds = [0, 0, 1, 1] active_count = 2
> ```

> **Example 2**
> - **Input:** `logits = np.array([[2.0, -3.0], [0.9, 6.0]])`, `threshold = 1.0`
> - **Expected Output:**
> ```text
> clamped = [[2.0, -3.0], [0.9, 5.0]] relu = [[2.0, 0.0], [0.9, 5.0]] preds = [[1, 0], [0, 1]] active_count = 2
> ```

**Hints:**
1. Use `np.clip(logits, -5.0, 5.0)` first.
2. Use `np.maximum(0.0, clamped)` to replace negatives with `0.0`.
3. Use `np.where(clamped >= threshold, 1, 0)` and `int(np.sum(preds))`.

**Shortcut Functions Explained (New in This Problem):**
- **`np.clip(a, a_min, a_max)`**
  - **What it does:** Limits every value in `a` to stay within `[a_min, a_max]`.
  - **Arguments:** `a` (array_like), `a_min` (lower bound or `None`), `a_max` (upper bound or `None`).
  - **Returns (Type & Shape):** `numpy.ndarray` with the same shape as `a`.
  - **Small Example:**
    ```python
    import numpy as np
    x = np.array([-10.0, -1.5, 2.0, 8.0])
    c = np.clip(x, -5.0, 5.0)
    print(c.shape, c.tolist())
    ```
    **Output:**
    ```text
    (4,) [-5.0, -1.5, 2.0, 5.0]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    x_l = [-10.0, -1.5, 2.0, 8.0]
    c_man = [min(5.0, max(-5.0, v)) for v in x_l]
    print((len(c_man),), c_man)
    ```
- **`np.maximum(x1, x2)`**
  - **What it does:** Takes elementwise maximum of two arrays (or an array and a broadcast scalar).
  - **Arguments:** `x1`, `x2` (array_like or scalar).
  - **Returns (Type & Shape):** `numpy.ndarray` of broadcasted shape (here same shape as `x2`).
  - **Small Example:**
    ```python
    import numpy as np
    z = np.array([-2.0, 0.0, 3.5])
    r = np.maximum(0.0, z)
    print(r.shape, r.tolist())
    ```
    **Output:**
    ```text
    (3,) [0.0, 0.0, 3.5]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    z_l = [-2.0, 0.0, 3.5]
    r_man = [v if v > 0.0 else 0.0 for v in z_l]
    print((len(r_man),), r_man)
    ```
- **`np.where(condition, x, y)`**
  - **What it does:** Vectorized ternary expression: returns element from `x` where `condition` is `True`, else from `y`.
  - **Arguments:** `condition` (boolean array), `x` (true-branch values/scalar), `y` (false-branch values/scalar).
  - **Returns (Type & Shape):** `numpy.ndarray` matching the broadcasted shape of `condition`, `x`, and `y`.
  - **Small Example:**
    ```python
    import numpy as np
    scores = np.array([-1.0, 0.2, 1.8, 0.0])
    labels = np.where(scores >= 0.0, 1, 0)
    print(labels.dtype, labels.shape, labels.tolist())
    ```
    **Output:**
    ```text
    int64 (4,) [0, 1, 1, 1]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    scores_l = [-1.0, 0.2, 1.8, 0.0]
    labels_man = [1 if s >= 0.0 else 0 for s in scores_l]
    print((len(labels_man),), labels_man)
    ```
- **`np.sum(a, axis=None)`**
  - **What it does:** Sums all elements of `a` (when `axis=None`) or along a chosen axis.
  - **Arguments:** `a` (array_like), `axis` (`None`, `int`, or tuple), `keepdims` (`bool`).
  - **Returns (Type & Shape):** NumPy scalar (shape `()`) if `axis=None`, or `ndarray` with reduced axis.
  - **Small Example:**
    ```python
    import numpy as np
    mask = np.array([1, 0, 1, 1])
    total = int(np.sum(mask))
    print(type(total).__name__, total)
    ```
    **Output:**
    ```text
    int 3
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    mask_l = [1, 0, 1, 1]
    total_man = 0
    for m in mask_l:
        total_man += m
    print(total_man)
    ```

**Solution:**
```python
import numpy as np

def sanitize_and_predict(logits: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    clamped = np.clip(logits.astype(np.float64), -5.0, 5.0)
    relu_vals = np.maximum(0.0, clamped)
    preds = np.where(clamped >= threshold, 1, 0)
    active_count = int(np.sum(preds))
    return clamped, relu_vals, preds, active_count
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1:
clamped = [-5.0, -0.4, 0.5, 5.0] relu = [0.0, 0.0, 0.5, 5.0] preds = [0, 0, 1, 1] active_count = 2

Example 2:
clamped = [[2.0, -3.0], [0.9, 5.0]] relu = [[2.0, 0.0], [0.9, 5.0]] preds = [[1, 0], [0, 1]] active_count = 2
```

**Explanation of the Output:** In Example 1, `-8.0` and `7.2` clip to `-5.0` and `5.0`. `np.maximum(0.0, clamped)` zeroes both negative entries, leaving `[0.0, 0.0, 0.5, 5.0]`. Two entries (`0.5` and `5.0`) meet `>= 0.0`, giving `preds = [0, 0, 1, 1]` and `active_count = 2`.

---

## Level 2: Single Neuron

*Build one artificial neuron from scratch: linear score `z = x @ w + b`, activation functions, MSE & Binary Cross-Entropy loss, gradient calculation, and training on AND/OR gates.*

### Problem 5: Single Artificial Neuron Forward Pass
**Difficulty:** Easy | **Level:** Level 2: Single Neuron

**Concept Note:** An artificial neuron computes a weighted sum `z = x @ w + b` and squashes `z` into probability `(0, 1)` with the sigmoid function `1 / (1 + exp(-z))`. Accepting either a single 1D sample `(D,)` or a 2D batch `(B, D)` cleanly with `np.asarray` makes the neuron flexible.

**Problem Statement:** Write `single_neuron_forward(X, w, b)` taking input `X` of shape `(D,)` or `(B, D)`, weights `w` of shape `(D,)`, and scalar bias `b`, returning `(z, a)` where `z = X @ w + b` and `a = 1 / (1 + exp(-z))`.

**Function Signature:**
```python
def single_neuron_forward(X: np.ndarray, w: np.ndarray, b: float) -> tuple[np.ndarray, np.ndarray]:
```

**Constraints:**
- `X` has shape `(D,)` or `(B, D)`; `w` has shape `(D,)`; `b` is a float.
- Output `z` and `a` have shape `()` for 1D `X` or `(B,)` for 2D `X`.
- Do not loop over batch rows.

**Examples:**
> **Example 1**
> - **Input:** `X = np.array([2.0, -1.0])`, `w = np.array([0.5, 1.0])`, `b = 0.0`
> - **Expected Output:**
> ```text
> z = 0.0000, a = 0.5000, shape = ()
> ```

> **Example 2**
> - **Input:** `X = np.array([[0.0, 0.0], [2.0, 1.0], [-2.0, -1.0]])`, `w = np.array([1.0, 1.0])`, `b = -0.5`
> - **Expected Output:**
> ```text
> z = [-0.5, 2.5, -3.5] a = [0.377541, 0.924142, 0.029312] shape = (3,)
> ```

**Hints:**
1. Use `np.asarray(X, dtype=np.float64)` so existing `float64` arrays aren't copied unnecessarily.
2. In NumPy, `X @ w` automatically handles both `(D,) @ (D,) -> ()` and `(B, D) @ (D,) -> (B,)`.
3. Compute sigmoid using `1.0 / (1.0 + np.exp(-z))`.

**Shortcut Functions Explained (New in This Problem):**
- **`np.asarray(a, dtype=None)`**
  - **What it does:** Converts input to an `ndarray`, avoiding an extra memory copy if `a` is already an `ndarray` of the same dtype.
  - **Arguments:** `a` (array_like), `dtype` (optional target dtype).
  - **Returns (Type & Shape):** `numpy.ndarray` matching `a`'s shape.
  - **Small Example:**
    ```python
    import numpy as np
    arr = np.array([1.0, 2.0])
    same = np.asarray(arr, dtype=np.float64)
    print(same is arr, same.shape, same.dtype)
    ```
    **Output:**
    ```text
    True (2,) float64
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    arr_list = [1.0, 2.0]
    same_manual = arr_list if isinstance(arr_list, list) else list(arr_list)
    print((len(same_manual),), same_manual)
    ```
- **`np.exp(x)`**
  - **What it does:** Computes `e^x` elementwise across scalars or arrays of any shape.
  - **Arguments:** `x` (array_like or scalar).
  - **Returns (Type & Shape):** `numpy.ndarray` (or NumPy scalar for 0D) with identical shape to `x`.
  - **Small Example:**
    ```python
    import math, numpy as np
    z = np.array([0.0, 1.0, -1.0])
    res = np.exp(z)
    print(res.shape, np.round(res, 4).tolist())
    ```
    **Output:**
    ```text
    (3,) [1.0, 2.7183, 0.3679]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    import math
    z_l = [0.0, 1.0, -1.0]
    res_man = [math.exp(v) for v in z_l]
    print((len(res_man),), [round(v, 4) for v in res_man])
    ```

**Solution:**
```python
import numpy as np

def single_neuron_forward(X: np.ndarray, w: np.ndarray, b: float) -> tuple[np.ndarray, np.ndarray]:
    X_arr = np.asarray(X, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    z = X_arr @ w_arr + float(b)
    a = 1.0 / (1.0 + np.exp(-z))
    return np.asarray(z), np.asarray(a)
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1:
z = 0.0000, a = 0.5000, shape = ()

Example 2:
z = [-0.5, 2.5, -3.5] a = [0.377541, 0.924142, 0.029312] shape = (3,)
```

**Explanation of the Output:** In Example 1, `2.0*0.5 + (-1.0)*1.0 + 0.0 = 0.0`, and `sigmoid(0.0) = 1 / (1 + e^0) = 0.5`. In Example 2, three samples produce logits `[-0.5, 2.5, -3.5]`, which sigmoid maps to `[0.377541, 0.924142, 0.029312]`—clearly separating positive sum from negative sum.

---

### Problem 6: Activation Functions Suite (Sigmoid, Tanh, ReLU, Leaky ReLU)
**Difficulty:** Easy | **Level:** Level 2: Single Neuron

**Concept Note:** Without non-linear activation functions, any stack of linear layers collapses to one linear layer. Large negative inputs in naive sigmoid `exp(-z)` can overflow `float64`; splitting `z >= 0` and `z < 0` via `np.where` keeps sigmoid numerically stable across any input magnitude.

**Problem Statement:** Write `activate(z, kind, alpha=0.01)` supporting `'sigmoid'`, `'tanh'`, `'relu'`, and `'leaky_relu'`. Ensure `'sigmoid'` does not overflow on extreme values like `-1000.0` or `+1000.0`, and raise `ValueError` for unknown `kind`.

**Function Signature:**
```python
def activate(z: np.ndarray, kind: str, alpha: float = 0.01) -> np.ndarray:
```

**Constraints:**
- `z` can be any float NumPy array of any shape.
- `kind` in `{'sigmoid', 'tanh', 'relu', 'leaky_relu'}`.
- No `inf` or `nan` on `z = np.array([-1000.0, 0.0, 1000.0])` for `'sigmoid'`.

**Examples:**
> **Example 1**
> - **Input:** `z = np.array([-1000.0, 0.0, 1000.0])`, `kind = 'sigmoid'`
> - **Expected Output:**
> ```text
> Example 1 (sigmoid extreme): [7.124576406741286e-218, 0.5, 1.0]
> ```

> **Example 2**
> - **Input:** `z = np.array([-2.0, 0.0, 3.0])` across `'tanh'`, `'relu'`, and `'leaky_relu'` (`alpha=0.1`)
> - **Expected Output:**
> ```text
> tanh:       [-0.964028, 0.0, 0.995055]
> relu:       [0.0, 0.0, 3.0]
> leaky_relu: [-0.2, 0.0, 3.0]
> ```

**Hints:**
1. For stable sigmoid: when `z >= 0`, compute `1 / (1 + exp(-z))`; when `z < 0`, compute `exp(z) / (1 + exp(z))`.
2. Notice `np.where(z >= 0, ...)` evaluates both branches before picking! Clamp `z` into `[-500, 500]` first or mask cleanly so `exp` never sees `+1000`.
3. Use `np.tanh(z)`, `np.maximum(0.0, z)`, and `np.where(z > 0.0, z, alpha * z)`.

**Shortcut Functions Explained (New in This Problem):**
- **`np.tanh(x)`**
  - **What it does:** Computes hyperbolic tangent `(e^x - e^(-x)) / (e^x + e^(-x))` smoothly mapping values into `(-1.0, 1.0)`.
  - **Arguments:** `x` (array_like).
  - **Returns (Type & Shape):** `numpy.ndarray` of identical shape to `x`.
  - **Small Example:**
    ```python
    import numpy as np
    z = np.array([-2.0, 0.0, 2.0])
    t = np.tanh(z)
    print(t.shape, np.round(t, 4).tolist())
    ```
    **Output:**
    ```text
    (3,) [-0.964, 0.0, 0.964]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    import math
    z_l = [-2.0, 0.0, 2.0]
    t_man = [(math.exp(v) - math.exp(-v)) / (math.exp(v) + math.exp(-v)) for v in z_l]
    print((len(t_man),), [round(v, 4) for v in t_man])
    ```

**Solution:**
```python
import numpy as np

def activate(z: np.ndarray, kind: str, alpha: float = 0.01) -> np.ndarray:
    z_arr = np.asarray(z, dtype=np.float64)
    if kind == "sigmoid":
        z_safe = np.clip(z_arr, -500.0, 500.0)
        return np.where(
            z_safe >= 0.0,
            1.0 / (1.0 + np.exp(-z_safe)),
            np.exp(z_safe) / (1.0 + np.exp(z_safe)),
        )
    if kind == "tanh":
        return np.tanh(z_arr)
    if kind == "relu":
        return np.maximum(0.0, z_arr)
    if kind == "leaky_relu":
        return np.where(z_arr > 0.0, z_arr, alpha * z_arr)
    raise ValueError(f"Unknown activation: {kind}")
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1 (sigmoid extreme): [7.124576406741286e-218, 0.5, 1.0]

Example 2:
tanh:       [-0.964028, 0.0, 0.995055]
relu:       [0.0, 0.0, 3.0]
leaky_relu: [-0.2, 0.0, 3.0]
```

**Explanation of the Output:** Example 1 clips `-1000` and `1000` to `[-500, 500]` before applying the split sigmoid formula, returning exact finite values `[7.12e-218, 0.5, 1.0]` with zero overflow warnings. Example 2 demonstrates `tanh` saturating smoothly at `[-0.964028, 0.0, 0.995055]`, `relu` zeroing `-2.0`, and `leaky_relu` keeping a small negative slope `-2.0 * 0.1 = -0.2`.

---

### Problem 7: Regression & Binary Loss Functions (MSE & Binary Cross-Entropy)
**Difficulty:** Easy | **Level:** Level 2: Single Neuron

**Concept Note:** A loss function collapses all prediction errors across a batch into one scalar score that training tries to minimize. Mean Squared Error (`MSE`) penalizes continuous regression errors, while Binary Cross-Entropy (`BCE`) scores probabilities `y_hat` in `(0, 1)` and needs `np.clip` to prevent `log(0)`.

**Problem Statement:** Write `compute_losses(y_true, y_pred, eps=1e-12)` returning `(mse, bce)` as Python floats, where `mse = mean((y_pred - y_true)^2)` and `bce = -mean(y_true * log(p) + (1 - y_true) * log(1 - p))` with `p = np.clip(y_pred, eps, 1.0 - eps)`.

**Function Signature:**
```python
def compute_losses(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> tuple[float, float]:
```

**Constraints:**
- `y_true` and `y_pred` have identical shapes (e.g. `(B,)` or `(B, 1)`).
- `eps = 1e-12` must guard both `p` and `1 - p` inside `np.log`.
- Return standard Python `(float, float)`.

**Examples:**
> **Example 1**
> - **Input:** `y_true = np.array([1.0, 0.0, 1.0])`, `y_pred = np.array([0.9, 0.1, 0.8])`
> - **Expected Output:**
> ```text
> mse = 0.020000, bce = 0.144622
> ```

> **Example 2**
> - **Input:** `y_true = np.array([1.0, 0.0])`, `y_pred = np.array([0.0, 1.0])` (confident wrong predictions)
> - **Expected Output:**
> ```text
> mse = 1.000000, bce = 27.631032
> ```

**Hints:**
1. Use `np.square(y_pred - y_true)` and `np.mean(...)` for MSE.
2. Clip `y_pred` to `[eps, 1.0 - eps]` before calling `np.log`.
3. Wrap both results in `float(...)`.

**Shortcut Functions Explained (New in This Problem):**
- **`np.square(x)`**
  - **What it does:** Computes elementwise `x²` cleanly on arrays without modifying the input.
  - **Arguments:** `x` (array_like).
  - **Returns (Type & Shape):** `numpy.ndarray` of identical shape to `x`.
  - **Small Example:**
    ```python
    import numpy as np
    diff = np.array([-2.0, 0.5, 3.0])
    sq = np.square(diff)
    print(sq.shape, sq.tolist())
    ```
    **Output:**
    ```text
    (3,) [4.0, 0.25, 9.0]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    diff_l = [-2.0, 0.5, 3.0]
    sq_man = [v * v for v in diff_l]
    print((len(sq_man),), sq_man)
    ```
- **`np.log(x)`**
  - **What it does:** Computes elementwise natural logarithm `ln(x)` (base `e`).
  - **Arguments:** `x` (array_like with positive values `> 0`).
  - **Returns (Type & Shape):** `numpy.ndarray` of identical shape to `x`.
  - **Small Example:**
    ```python
    import numpy as np
    p = np.array([0.5, 1.0, np.e])
    lg = np.log(p)
    print(lg.shape, np.round(lg, 6).tolist())
    ```
    **Output:**
    ```text
    (3,) [-0.693147, 0.0, 1.0]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    import math
    p_l = [0.5, 1.0, math.e]
    lg_man = [math.log(v) for v in p_l]
    print((len(lg_man),), [round(v, 6) for v in lg_man])
    ```

**Solution:**
```python
import numpy as np

def compute_losses(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> tuple[float, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mse = float(np.mean(np.square(yp - yt)))
    p = np.clip(yp, eps, 1.0 - eps)
    bce = float(-np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p)))
    return mse, bce
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1:
mse = 0.020000, bce = 0.144622

Example 2:
mse = 1.000000, bce = 27.631032
```

**Explanation of the Output:** In Example 1, squared errors `[0.01, 0.01, 0.04]` average to `0.02`, while BCE averages `-ln(0.9)`, `-ln(0.9)`, `-ln(0.8)` to `0.144622`. In Example 2, completely wrong predictions `0.0` vs `1.0` clip to `1e-12` instead of crashing with `log(0)`, yielding a large finite BCE penalty `27.631032`.

---

### Problem 8: Single Neuron Gradient & One Update Step
**Difficulty:** Medium | **Level:** Level 2: Single Neuron

**Concept Note:** With Sigmoid output `y_hat` and Binary Cross-Entropy loss, the derivative of the loss with respect to the pre-activation `z` simplifies miraculously to `dz = y_hat - y`. Then the weight gradient is `dw = (1 / B) * (X.T @ dz)` and bias gradient is `db = mean(dz)`.

**Problem Statement:** Write `single_neuron_step(X, y, w, b, lr)` that runs one forward pass (`sigmoid`), computes BCE loss before the update, computes gradients `dw` and `db`, updates `w_new = w - lr * dw` and `b_new = b - lr * db`, and returns `(w_new, b_new, loss_before, loss_after)`.

**Function Signature:**
```python
def single_neuron_step(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, lr: float) -> tuple[np.ndarray, float, float, float]:
```

**Constraints:**
- `X` has shape `(B, D)`, `y` has shape `(B,)` or `(B, 1)`, `w` has shape `(D,)` or `(D, 1)`.
- Normalize `y` to `(B, 1)` and `w` to `(D, 1)` internally with `.reshape(-1, 1)` so matrix shapes never broadcast wrong!
- Return `w_new` with the same shape as input `w`, and floats `b_new, loss_before, loss_after`.

**Examples:**
> **Example 1**
> - **Input:** `X = [[0, 0], [0, 1], [1, 0], [1, 1]]`, `y = [0, 1, 1, 1]` (OR), `w = [0.0, 0.0]`, `b = 0.0`, `lr = 0.5`
> - **Expected Output:**
> ```text
> w_new = [0.125, 0.125], b_new = 0.125000, loss: 0.693147 -> 0.608150
> ```

> **Example 2**
> - **Input:** `X = [[1.0, -2.0], [2.0, 1.0]]`, `y = [0.0, 1.0]`, `w = [0.2, -0.3]`, `b = 0.1`, `lr = 0.2`
> - **Expected Output:**
> ```text
> w_new = [0.218938, -0.112793], b_new = 0.073922, loss: 0.919646 -> 0.749507
> ```

**Hints:**
1. Reshape `y_col = y.reshape(-1, 1)` and `w_col = w.reshape(-1, 1)` to guard against accidental `(B,)` vs `(B, 1)` outer products.
2. Forward: `z = X @ w_col + b`, `y_hat = 1 / (1 + np.exp(-np.clip(z, -500, 500)))`.
3. Gradient: `dz = y_hat - y_col`, `dw = (X.T @ dz) / len(X)`, `db = float(np.mean(dz))`.

**Shortcut Functions Explained (New in This Problem):**
- **`arr.reshape(-1, 1)`**
  - **What it does:** Forces a 1D `(B,)` or `(B, 1)` array into an explicit 2D column vector `(B, 1)`; `-1` auto-computes `B`.
  - **Arguments:** `-1` (inferred axis length), `1` (single column).
  - **Returns (Type & Shape):** `numpy.ndarray` of shape `(B, 1)`.
  - **Small Example:**
    ```python
    import numpy as np
    y = np.array([0.0, 1.0, 1.0])
    y_col = y.reshape(-1, 1)
    print(y.shape, '->', y_col.shape, y_col.tolist())
    ```
    **Output:**
    ```text
    (3,) -> (3, 1) [[0.0], [1.0], [1.0]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    y_l = [0.0, 1.0, 1.0]
    y_col_man = [[val] for val in y_l]
    print((len(y_col_man), 1), y_col_man)
    ```

**Solution:**
```python
import numpy as np

def single_neuron_step(
    X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, lr: float
) -> tuple[np.ndarray, float, float, float]:
    X_arr = np.asarray(X, dtype=np.float64)
    y_col = np.asarray(y, dtype=np.float64).reshape(-1, 1)
    orig_w_shape = np.asarray(w).shape
    w_col = np.asarray(w, dtype=np.float64).reshape(-1, 1)
    B = X_arr.shape[0]

    def _bce(y_t: np.ndarray, w_v: np.ndarray, b_v: float) -> tuple[np.ndarray, float]:
        z = np.clip(X_arr @ w_v + b_v, -500.0, 500.0)
        p = 1.0 / (1.0 + np.exp(-z))
        p_clip = np.clip(p, 1e-12, 1.0 - 1e-12)
        loss = float(-np.mean(y_t * np.log(p_clip) + (1.0 - y_t) * np.log(1.0 - p_clip)))
        return p, loss

    y_hat, loss_before = _bce(y_col, w_col, float(b))
    dz = y_hat - y_col
    dw = (X_arr.T @ dz) / B
    db = float(np.mean(dz))

    w_new = w_col - lr * dw
    b_new = float(b) - lr * db
    _, loss_after = _bce(y_col, w_new, b_new)
    return w_new.reshape(orig_w_shape), b_new, loss_before, loss_after
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1:
w_new = [0.125, 0.125], b_new = 0.125000, loss: 0.693147 -> 0.608150

Example 2:
w_new = [0.218938, -0.112793], b_new = 0.073922, loss: 0.919646 -> 0.749507
```

**Explanation of the Output:** In Example 1, starting at `w=[0, 0], b=0`, every prediction is `0.5` so `loss_before = ln(2) = 0.693147`. Here `dz = y_hat - y = [0.5, -0.5, -0.5, -0.5]`, giving `dw = (X.T @ dz) / 4 = [-0.25, -0.25]` and `db = -0.25`. With `lr = 0.5`, `w_new = [0.125, 0.125]` and `b_new = 0.125`, immediately dropping BCE loss from `0.693147` to `0.608150`.

---

### Problem 9: Train a Single Neuron on Linearly Separable Logic Gates
**Difficulty:** Medium | **Level:** Level 2: Single Neuron

**Concept Note:** Repeating `forward -> loss -> gradient -> step` over hundreds of epochs slides the linear decision boundary `w · x + b = 0` until it cleanly separates linearly separable classes like AND or OR.

**Problem Statement:** Write `train_single_neuron(X, y, lr=0.5, epochs=300)` that initializes weights `w = np.zeros(D)` and `b = 0.0`, runs `epochs` gradient descent updates (logging `(epoch, loss)` every 100 epochs via `enumerate`), and returns `(w, b, checkpoints, preds)` where `preds` are binary `0/1` integer predictions (`prob >= 0.5`).

**Function Signature:**
```python
def train_single_neuron(X: np.ndarray, y: np.ndarray, lr: float = 0.5, epochs: int = 300) -> tuple[np.ndarray, float, list[tuple[int, float]], np.ndarray]:
```

**Constraints:**
- `X` has shape `(B, D)`, `y` has shape `(B,)` with values in `{0, 1}`.
- Log checkpoints at epochs `0, 100, 200, ...` and the final epoch.
- `preds` must have shape `(B,)` and dtype `int`.

**Examples:**
> **Example 1**
> - **Input:** OR gate: `X = [[0,0],[0,1],[1,0],[1,1]]`, `y = [0, 1, 1, 1]`, `lr = 1.0`, `epochs = 300`
> - **Expected Output:**
> ```text
> w = [6.1931, 6.1931] b = -2.6136 preds = [0, 1, 1, 1]
> checkpoints = [(0, 0.693147), (100, 0.089409), (200, 0.046922), (299, 0.03155)]
> ```

> **Example 2**
> - **Input:** AND gate: `X = [[0,0],[0,1],[1,0],[1,1]]`, `y = [0, 0, 0, 1]`, `lr = 1.0`, `epochs = 300`
> - **Expected Output:**
> ```text
> w = [5.0122, 5.0122] b = -7.702 preds = [0, 0, 0, 1]
> checkpoints = [(0, 0.693147), (100, 0.142644), (200, 0.081275), (299, 0.056514)]
> ```

**Hints:**
1. Allocate initial weights with `np.zeros((D, 1))`.
2. Collect per-epoch losses in a list, then build `(epoch, loss)` checkpoints using `enumerate(loss_history)`!
3. Threshold final probabilities with `(probs.ravel() >= 0.5).astype(int)`.

**Shortcut Functions Explained (New in This Problem):**
- **`np.zeros(shape, dtype=float)`**
  - **What it does:** Creates an array filled with `0.0` of the requested shape and dtype.
  - **Arguments:** `shape` (`int` or tuple of `int`s), `dtype` (default `np.float64`).
  - **Returns (Type & Shape):** `numpy.ndarray` of shape `shape` filled with zeros.
  - **Small Example:**
    ```python
    import numpy as np
    w = np.zeros((3, 1))
    print(w.shape, w.dtype, w.tolist())
    ```
    **Output:**
    ```text
    (3, 1) float64 [[0.0], [0.0], [0.0]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    w_man = [[0.0] for _ in range(3)]
    print((len(w_man), 1), w_man)
    ```
- **`enumerate(iterable, start=0)`**
  - **What it does:** Wraps any Python iterable to yield `(index, item)` pairs without maintaining a manual counter variable.
  - **Arguments:** `iterable` (sequence/generator), `start` (starting integer index, default `0`).
  - **Returns (Type & Shape):** `enumerate` iterator yielding `(int, element)` tuples.
  - **Small Example:**
    ```python
    losses = [0.69, 0.42, 0.21]
    logged = [(ep, val) for ep, val in enumerate(losses) if ep % 2 == 0]
    print(type(enumerate(losses)).__name__, logged)
    ```
    **Output:**
    ```text
    enumerate [(0, 0.69), (2, 0.21)]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    losses_m = [0.69, 0.42, 0.21]
    logged_man = []
    i = 0
    for val in losses_m:
        if i % 2 == 0:
            logged_man.append((i, val))
        i += 1
    print(logged_man)
    ```
- **`arr.astype(dtype)`**
  - **What it does:** Returns a copy of `arr` cast to a specified data type (e.g. turning `bool` predictions into `0`/`1` `int`).
  - **Arguments:** `dtype` (NumPy/Python type such as `int`, `np.float64`, `np.float32`).
  - **Returns (Type & Shape):** `numpy.ndarray` with the same shape as `arr` and new `dtype`.
  - **Small Example:**
    ```python
    import numpy as np
    probs = np.array([0.12, 0.88, 0.50])
    preds = (probs >= 0.5).astype(int)
    print(preds.dtype, preds.shape, preds.tolist())
    ```
    **Output:**
    ```text
    int64 (3,) [0, 1, 1]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    probs_l = [0.12, 0.88, 0.50]
    preds_man = [1 if p >= 0.5 else 0 for p in probs_l]
    print((len(preds_man),), preds_man)
    ```
- **`arr.ravel()`**
  - **What it does:** Flattens a multi-dimensional array into a 1D array `(N,)` without copying when possible.
  - **Arguments:** `order='C'` (row-major default).
  - **Returns (Type & Shape):** 1D `numpy.ndarray` of shape `(arr.size,)`.
  - **Small Example:**
    ```python
    import numpy as np
    col = np.array([[0.1], [0.9], [0.7]])
    flat = col.ravel()
    print(col.shape, '->', flat.shape, flat.tolist())
    ```
    **Output:**
    ```text
    (3, 1) -> (3,) [0.1, 0.9, 0.7]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    col_l = [[0.1], [0.9], [0.7]]
    flat_man = [item for row in col_l for item in row]
    print((len(flat_man),), flat_man)
    ```

**Solution:**
```python
import numpy as np

def train_single_neuron(
    X: np.ndarray, y: np.ndarray, lr: float = 0.5, epochs: int = 300
) -> tuple[np.ndarray, float, list[tuple[int, float]], np.ndarray]:
    X_arr = np.asarray(X, dtype=np.float64)
    y_col = np.asarray(y, dtype=np.float64).reshape(-1, 1)
    B, D = X_arr.shape
    w = np.zeros((D, 1), dtype=np.float64)
    b = 0.0
    loss_history = []

    for _ in range(epochs):
        z = np.clip(X_arr @ w + b, -500.0, 500.0)
        probs = 1.0 / (1.0 + np.exp(-z))
        p_clip = np.clip(probs, 1e-12, 1.0 - 1e-12)
        loss = float(-np.mean(y_col * np.log(p_clip) + (1.0 - y_col) * np.log(1.0 - p_clip)))
        loss_history.append(loss)

        dz = probs - y_col
        dw = (X_arr.T @ dz) / B
        db = float(np.mean(dz))
        w -= lr * dw
        b -= lr * db

    checkpoints = [
        (ep, round(val, 6))
        for ep, val in enumerate(loss_history)
        if ep % 100 == 0 or ep == epochs - 1
    ]
    final_probs = 1.0 / (1.0 + np.exp(-np.clip(X_arr @ w + b, -500.0, 500.0)))
    preds = (final_probs.ravel() >= 0.5).astype(int)
    return w.ravel(), float(b), checkpoints, preds
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1 (OR gate):
w = [6.1931, 6.1931] b = -2.6136 preds = [0, 1, 1, 1]
checkpoints = [(0, 0.693147), (100, 0.089409), (200, 0.046922), (299, 0.03155)]

Example 2 (AND gate):
w = [5.0122, 5.0122] b = -7.702 preds = [0, 0, 0, 1]
checkpoints = [(0, 0.693147), (100, 0.142644), (200, 0.081275), (299, 0.056514)]
```

**Explanation of the Output:** For OR, the neuron learns positive weights `[6.1931, 6.1931]` and bias `-2.6136`, so any input with at least one `1` exceeds `0` and predicts `1` (final loss `0.03155`). For AND, it learns `[5.0122, 5.0122]` with a larger negative bias `-7.702`, so only `[1, 1]` exceeds `0` (`5.0122 + 5.0122 - 7.702 > 0`, final loss `0.056514`).

---

## Level 3: Multi-Layer Network & Backpropagation

*Move past linear limits (XOR): implement multi-layer forward passes, activation derivatives, dense backward chain rules, numerically stable Softmax + Cross-Entropy, finite-difference gradient checking, and full XOR training.*

### Problem 10: Why One Neuron Fails: 2-Layer MLP Forward Pass for XOR
**Difficulty:** Medium | **Level:** Level 3: Multi-Layer Network & Backpropagation

**Concept Note:** A single line cannot separate XOR (`[0,0]->0, [0,1]->1, [1,0]->1, [1,1]->0`). Stacking a hidden ReLU layer `(D -> H)` followed by a Sigmoid output layer `(H -> 1)` bends the input space so the output neuron can separate XOR cleanly. We also save intermediate `(Z1, A1, Z2, A2)` in a `cache` dict for backprop.

**Problem Statement:** Write `mlp_forward_2layer(X, params)` taking batch `X` `(B, D)` and `params` dict containing `W1 (D, H)`, `b1 (1, H)`, `W2 (H, 1)`, `b2 (1, 1)`. Compute `Z1 = X @ W1 + b1`, `A1 = ReLU(Z1)`, `Z2 = A1 @ W2 + b2`, `A2 = Sigmoid(Z2)`, and return `(np.round(A2, 6), cache)`.

**Function Signature:**
```python
def mlp_forward_2layer(X: np.ndarray, params: dict) -> tuple[np.ndarray, dict]:
```

**Constraints:**
- `X.shape == (B, D)`, `W1.shape == (D, H)`, `b1.shape == (1, H)` or `(H,)`, `W2.shape == (H, 1)`.
- `cache` must store `'X'`, `'Z1'`, `'A1'`, `'Z2'`, and `'A2'`.
- Round returned probabilities to 6 decimals with `np.round(A2, 6)`.

**Examples:**
> **Example 1**
> - **Input:** Canonical XOR weights: `W1=[[1, 1], [1, 1]]`, `b1=[[0.0, -1.0]]`, `W2=[[6.0], [-12.0]]`, `b2=[[-3.0]]` on `X = [[0,0],[0,1],[1,0],[1,1]]`
> - **Expected Output:**
> ```text
> A1 (hidden ReLU) = [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [2.0, 1.0]]
> A2 (probs)       = [0.047426, 0.952574, 0.952574, 0.047426]
> preds            = [0, 1, 1, 0]
> ```

> **Example 2**
> - **Input:** Single query `X = np.array([[1.0, 0.0]])` with the same XOR network
> - **Expected Output:**
> ```text
> Z1 = [[1.0, 0.0]] A1 = [[1.0, 0.0]] prob = 0.952574
> ```

**Hints:**
1. Compute Layer 1: `Z1 = X @ params['W1'] + params['b1']`, `A1 = np.maximum(0.0, Z1)`.
2. Compute Layer 2: `Z2 = A1 @ params['W2'] + params['b2']`, then numerically stable Sigmoid.
3. Pack all intermediates into a dictionary so later backward functions can read them.

**Shortcut Functions Explained (New in This Problem):**
- **`np.round(a, decimals=0)`**
  - **What it does:** Rounds every floating-point entry of `a` to the given number of decimal places.
  - **Arguments:** `a` (array_like), `decimals` (`int`, default `0`).
  - **Returns (Type & Shape):** `numpy.ndarray` with the same shape as `a`.
  - **Small Example:**
    ```python
    import numpy as np
    p = np.array([0.00669285, 0.99330715])
    r = np.round(p, 4)
    print(r.shape, r.tolist())
    ```
    **Output:**
    ```text
    (2,) [0.0067, 0.9933]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    p_l = [0.00669285, 0.99330715]
    r_man = [round(v, 4) for v in p_l]
    print((len(r_man),), r_man)
    ```

**Solution:**
```python
import numpy as np

def mlp_forward_2layer(X: np.ndarray, params: dict) -> tuple[np.ndarray, dict]:
    X_arr = np.asarray(X, dtype=np.float64)
    Z1 = X_arr @ params["W1"] + params["b1"]
    A1 = np.maximum(0.0, Z1)
    Z2 = A1 @ params["W2"] + params["b2"]
    Z2_safe = np.clip(Z2, -500.0, 500.0)
    A2 = np.where(
        Z2_safe >= 0.0,
        1.0 / (1.0 + np.exp(-Z2_safe)),
        np.exp(Z2_safe) / (1.0 + np.exp(Z2_safe)),
    )
    cache = {"X": X_arr, "Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2}
    return np.round(A2, 6), cache
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1 (All 4 XOR inputs):
A1 (hidden ReLU) = [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [2.0, 1.0]]
A2 (probs)       = [0.047426, 0.952574, 0.952574, 0.047426]
preds            = [0, 1, 1, 0]

Example 2 (Single sample [1, 0]):
Z1 = [[1.0, 0.0]] A1 = [[1.0, 0.0]] prob = 0.952574
```

**Explanation of the Output:** In Example 1, the first hidden neuron activates whenever `x1 + x2 >= 0` (`A1[:, 0] = [0, 1, 1, 2]`), while the second activates only when BOTH inputs are `1` (`A1[:, 1] = [0, 0, 0, 1]`). Weighting them `+6` and `-12` with bias `-3` turns `[0,0]` and `[1,1]` negative (`-3 -> 0.047426`) and `[0,1]`, `[1,0]` positive (`+3 -> 0.952574`), solving XOR!

---

### Problem 11: Activation Derivatives (ReLU', Sigmoid', Tanh')
**Difficulty:** Medium | **Level:** Level 3: Multi-Layer Network & Backpropagation

**Concept Note:** Backpropagation applies the chain rule layer by layer: given upstream loss gradient `dA = dL/dA` arriving at an activation output `A = f(Z)`, the pre-activation gradient is `dZ = dA * f'(Z)`. Notice Sigmoid's derivative `s*(1-s)` and Tanh's `1 - t^2` reuse the activation itself, while ReLU's is `1` where `Z > 0`.

**Problem Statement:** Write `activation_backward(dA, Z, kind)` returning `dZ = dA * f'(Z)` for `kind` in `{'relu', 'sigmoid', 'tanh'}`.

**Function Signature:**
```python
def activation_backward(dA: np.ndarray, Z: np.ndarray, kind: str) -> np.ndarray:
```

**Constraints:**
- `dA` and `Z` have identical shapes.
- For ReLU, treat `Z == 0.0` as derivative `0.0` (`Z > 0.0`).
- Guard Sigmoid against overflow via `np.clip(Z, -500.0, 500.0)`.

**Examples:**
> **Example 1**
> - **Input:** `dA = np.array([2.0, 5.0, -4.0])`, `Z = np.array([-1.0, 0.0, 3.0])`, `kind = 'relu'`
> - **Expected Output:**
> ```text
> Example 1 (relu backward): [0.0, 0.0, -4.0]
> ```

> **Example 2**
> - **Input:** `dA = np.array([1.0, 1.0])`, `Z = np.array([0.0, 2.0])` for `'sigmoid'` and `'tanh'`
> - **Expected Output:**
> ```text
> sigmoid backward: [0.25, 0.104994]
> tanh backward:    [1.0, 0.070651]
> ```

**Hints:**
1. For `'relu'`, multiply `dA * (Z > 0.0)` (or `(Z > 0.0).astype(np.float64)`).
2. For `'sigmoid'`, compute `s = 1 / (1 + exp(-clip(Z)))`, then `dA * s * (1.0 - s)`.
3. For `'tanh'`, compute `t = np.tanh(Z)`, then `dA * (1.0 - np.square(t))`.

**Shortcut Functions Explained (New in This Problem):**
- **`Boolean mask multiplication (Z > 0) * dA`**
  - **What it does:** Uses elementwise comparison `Z > 0` to build a `bool` mask where `True` acts as `1.0` and `False` as `0.0` in arithmetic.
  - **Arguments:** Boolean array `(Z > 0)` with same shape as `Z` and `dA`.
  - **Returns (Type & Shape):** `bool` `ndarray` from `Z > 0`; multiplying by float `dA` yields `float64` `ndarray` of the same shape.
  - **Small Example:**
    ```python
    import numpy as np
    Z = np.array([-1.5, 0.0, 2.5])
    dA = np.array([10.0, 20.0, -3.0])
    dZ = dA * (Z > 0)
    print(dZ.dtype, dZ.shape, dZ.tolist())
    ```
    **Output:**
    ```text
    float64 (3,) [0.0, 0.0, -3.0]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    Z_l = [-1.5, 0.0, 2.5]
    dA_l = [10.0, 20.0, -3.0]
    dZ_man = [g if z > 0.0 else 0.0 for g, z in zip(dA_l, Z_l)]
    print((len(dZ_man),), dZ_man)
    ```

**Solution:**
```python
import numpy as np

def activation_backward(dA: np.ndarray, Z: np.ndarray, kind: str) -> np.ndarray:
    dA_arr = np.asarray(dA, dtype=np.float64)
    Z_arr = np.asarray(Z, dtype=np.float64)
    if kind == "relu":
        return dA_arr * (Z_arr > 0.0).astype(np.float64)
    if kind == "sigmoid":
        z_safe = np.clip(Z_arr, -500.0, 500.0)
        s = np.where(
            z_safe >= 0.0,
            1.0 / (1.0 + np.exp(-z_safe)),
            np.exp(z_safe) / (1.0 + np.exp(z_safe)),
        )
        return dA_arr * s * (1.0 - s)
    if kind == "tanh":
        t = np.tanh(Z_arr)
        return dA_arr * (1.0 - np.square(t))
    raise ValueError(f"Unknown activation: {kind}")
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1 (relu backward): [0.0, 0.0, -4.0]

Example 2:
sigmoid backward: [0.25, 0.104994]
tanh backward:    [1.0, 0.070651]
```

**Explanation of the Output:** In Example 1, ReLU zeroes upstream gradients wherever `Z <= 0` (`-1.0` and `0.0`), passing `-4.0` through unchanged at `Z = 3.0`. In Example 2, at `Z = 0.0`, sigmoid has maximum slope `0.5 * 0.5 = 0.25` and tanh has slope `1 - 0^2 = 1.0`; at `Z = 2.0`, both saturate so their local gradients shrink to `0.104994` and `0.070651`.

---

### Problem 12: Dense Layer Backward Pass (Chain Rule for W, b, and A_prev)
**Difficulty:** Medium | **Level:** Level 3: Multi-Layer Network & Backpropagation

**Concept Note:** Given a dense forward pass `Z = A_prev @ W + b` and upstream gradient `dZ` of shape `(B, H_out)`, backpropagation produces three gradients whose shapes ALWAYS match the variables they differentiate: `dW = A_prev.T @ dZ` `(H_in, H_out)`, `db = sum(dZ, axis=0, keepdims=True)` `(1, H_out)`, and `dA_prev = dZ @ W.T` `(B, H_in)`.

**Problem Statement:** Write `dense_backward(dZ, A_prev, W)` returning `(dW, db, dA_prev)` for unaveraged upstream gradient `dZ` (if loss already divided by `B`, `dZ` already carries `1/B`, so `dense_backward` simply propagates the matrix chain rule without dividing by `B` again).

**Function Signature:**
```python
def dense_backward(dZ: np.ndarray, A_prev: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
```

**Constraints:**
- `dZ.shape == (B, H_out)`, `A_prev.shape == (B, H_in)`, `W.shape == (H_in, H_out)`.
- Returned shapes must be: `dW: (H_in, H_out)`, `db: (1, H_out)`, `dA_prev: (B, H_in)`.
- Do not divide by `B` inside `dense_backward` (loss gradient scales `dZ`).

**Examples:**
> **Example 1**
> - **Input:** `A_prev = [[1, 2], [3, 4]]` `(2, 2)`, `W = [[0.5, -1.0], [1.5, 2.0]]` `(2, 2)`, `dZ = [[0.5, -0.5], [1.0, 0.5]]` `(2, 2)`
> - **Expected Output:**
> ```text
> dW = [[3.5, 1.0], [5.0, 1.0]] shape = (2, 2)
> db = [[1.5, 0.0]] shape = (1, 2)
> dA_prev = [[0.75, -0.25], [0.0, 2.5]] shape = (2, 2)
> ```

> **Example 2**
> - **Input:** `A_prev = [[1, 0, -1]]` `(1, 3)`, `W = [[2], [3], [4]]` `(3, 1)`, `dZ = [[0.25]]` `(1, 1)`
> - **Expected Output:**
> ```text
> dW = [[0.25], [0.0], [-0.25]] db = [[0.25]] dA_prev = [[0.5, 0.75, 1.0]]
> ```

**Hints:**
1. Match shapes! `(H_in, B) @ (B, H_out) -> (H_in, H_out)` gives `dW = A_prev.T @ dZ`.
2. Bias `b` was broadcast across `B` rows during forward, so sum across `axis=0` with `keepdims=True`.
3. `(B, H_out) @ (H_out, H_in) -> (B, H_in)` gives `dA_prev = dZ @ W.T`.

**Shortcut Functions Explained (New in This Problem):**
- **`np.sum(a, axis=0, keepdims=True)`**
  - **What it does:** Sums rows down each column (`axis=0`) while preserving a `(1, H_out)` 2D bias shape instead of collapsing to `(H_out,)`.
  - **Arguments:** `a` (`ndarray` `(B, H_out)`), `axis=0` (sum over batch), `keepdims=True` (keep rank 2).
  - **Returns (Type & Shape):** `numpy.ndarray` of shape `(1, H_out)`.
  - **Small Example:**
    ```python
    import numpy as np
    dZ = np.array([[0.2, -0.5], [0.4, 0.1], [-0.1, 0.2]])
    db = np.sum(dZ, axis=0, keepdims=True)
    print(db.shape, np.round(db, 4).tolist())
    ```
    **Output:**
    ```text
    (1, 2) [[0.5, -0.2]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    dZ_l = [[0.2, -0.5], [0.4, 0.1], [-0.1, 0.2]]
    B, H = len(dZ_l), len(dZ_l[0])
    db_man = [[round(sum(dZ_l[r][c] for r in range(B)), 4) for c in range(H)]]
    print((1, H), db_man)
    ```

**Solution:**
```python
import numpy as np

def dense_backward(
    dZ: np.ndarray, A_prev: np.ndarray, W: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dZ_arr = np.asarray(dZ, dtype=np.float64)
    A_arr = np.asarray(A_prev, dtype=np.float64)
    W_arr = np.asarray(W, dtype=np.float64)

    dW = A_arr.T @ dZ_arr
    db = np.sum(dZ_arr, axis=0, keepdims=True)
    dA_prev = dZ_arr @ W_arr.T
    return dW, db, dA_prev
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1:
dW = [[3.5, 1.0], [5.0, 1.0]] shape = (2, 2)
db = [[1.5, 0.0]] shape = (1, 2)
dA_prev = [[0.75, -0.25], [0.0, 2.5]] shape = (2, 2)

Example 2:
dW = [[0.25], [0.0], [-0.25]] db = [[0.25]] dA_prev = [[0.5, 0.75, 1.0]]
```

**Explanation of the Output:** In Example 1, `dW = A1.T @ dZ1` sums outer products across both samples (`[[3.5, 1.0], [5.0, 1.0]]`), matching `W1.shape == (2, 2)`. `db` sums `dZ1` down rows to keep shape `(1, 2)` (`[[1.5, 0.0]]`), and `dA_prev = dZ1 @ W1.T` projects gradients back to `(2, 2)`.

---

### Problem 13: Numerically Stable Softmax & Categorical Cross-Entropy
**Difficulty:** Medium | **Level:** Level 3: Multi-Layer Network & Backpropagation

**Concept Note:** For `C` mutually exclusive classes, Softmax turns logits `(B, C)` into row-wise probabilities summing to `1`. Subtracting each row's maximum logit (`logits - max(logits)`) does not change Softmax mathematically, yet prevents `exp(1000)` overflow. Paired with Cross-Entropy, the logit gradient is simply `(probs - one_hot) / B`.

**Problem Statement:** Write `softmax_cross_entropy(logits, y_labels)` given raw logits `(B, C)` and integer labels `y_labels` `(B,)`. Return `(probs, loss, dlogits, preds)` where `preds = np.argmax(probs, axis=1)`.

**Function Signature:**
```python
def softmax_cross_entropy(logits: np.ndarray, y_labels: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
```

**Constraints:**
- `logits.shape == (B, C)` with `C >= 2`; `y_labels.shape == (B,)` with integers in `0..C-1`.
- Must handle large logits like `1000.0` without `NaN` or `inf`.
- `dlogits` must equal `(probs - one_hot) / B` with shape `(B, C)`.

**Examples:**
> **Example 1**
> - **Input:** `logits = np.array([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3]])`, `y_labels = np.array([0, 1])`
> - **Expected Output:**
> ```text
> probs = [[0.659001, 0.242433, 0.098566], [0.108604, 0.802479, 0.088917]]
> loss = 0.318540, preds = [0, 1]
> dlogits = [[-0.170499, 0.121216, 0.049283], [0.054302, -0.09876, 0.044459]]
> ```

> **Example 2**
> - **Input:** Extreme logits `logits = np.array([[1000.0, 1002.0, 998.0]])`, `y_labels = np.array([1])`
> - **Expected Output:**
> ```text
> probs = [[0.11731, 0.866813, 0.015876]] loss = 0.142932, preds = [1]
> ```

**Hints:**
1. Shift logits per row: `shifted = logits - np.max(logits, axis=1, keepdims=True)`.
2. Compute `exp_z = np.exp(shifted)` and `probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)`.
3. One-hot encode labels with `np.eye(C)[y_labels]` and clip `probs` before `np.log`.

**Shortcut Functions Explained (New in This Problem):**
- **`np.max(a, axis=1, keepdims=True)`**
  - **What it does:** Finds the maximum value across columns (`axis=1`) of each row while keeping shape `(B, 1)` for row-wise broadcasting.
  - **Arguments:** `a` (2D ndarray `(B, C)`), `axis=1`, `keepdims=True`.
  - **Returns (Type & Shape):** `numpy.ndarray` of shape `(B, 1)`.
  - **Small Example:**
    ```python
    import numpy as np
    Z = np.array([[1000.0, 1001.0, 999.0], [1.0, 3.0, 2.0]])
    m = np.max(Z, axis=1, keepdims=True)
    print(m.shape, (Z - m).tolist())
    ```
    **Output:**
    ```text
    (2, 1) [[-1.0, 0.0, -2.0], [-2.0, 0.0, -1.0]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    Z_l = [[1000.0, 1001.0, 999.0], [1.0, 3.0, 2.0]]
    m_man = [[max(row)] for row in Z_l]
    shifted_man = [[v - m_man[i][0] for v in row] for i, row in enumerate(Z_l)]
    print((len(m_man), 1), shifted_man)
    ```
- **`np.eye(N)[y]`**
  - **What it does:** Builds a `(N, N)` identity matrix and uses integer array indexing `[y]` to extract one-hot rows in one expression.
  - **Arguments:** `N` (number of classes `C`), `y` (1D integer array `(B,)`).
  - **Returns (Type & Shape):** `numpy.ndarray` of shape `(B, C)` (`float64`) with `1.0` at each sample's true class.
  - **Small Example:**
    ```python
    import numpy as np
    y = np.array([2, 0, 1])
    oh = np.eye(3)[y]
    print(oh.shape, oh.tolist())
    ```
    **Output:**
    ```text
    (3, 3) [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    y_l = [2, 0, 1]
    C = 3
    oh_man = [[1.0 if j == cls else 0.0 for j in range(C)] for cls in y_l]
    print((len(y_l), C), oh_man)
    ```
- **`np.argmax(a, axis=1)`**
  - **What it does:** Returns the column index of the maximum element in every row.
  - **Arguments:** `a` (2D ndarray `(B, C)`), `axis=1`.
  - **Returns (Type & Shape):** 1D `int64` `numpy.ndarray` of shape `(B,)`.
  - **Small Example:**
    ```python
    import numpy as np
    probs = np.array([[0.1, 0.7, 0.2], [0.8, 0.1, 0.1]])
    preds = np.argmax(probs, axis=1)
    print(preds.dtype, preds.shape, preds.tolist())
    ```
    **Output:**
    ```text
    int64 (2,) [1, 0]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    probs_l = [[0.1, 0.7, 0.2], [0.8, 0.1, 0.1]]
    preds_man = [row.index(max(row)) for row in probs_l]
    print((len(preds_man),), preds_man)
    ```

**Solution:**
```python
import numpy as np

def softmax_cross_entropy(
    logits: np.ndarray, y_labels: np.ndarray
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    Z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_labels, dtype=int)
    B, C = Z.shape

    shifted = Z - np.max(Z, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)

    one_hot = np.eye(C, dtype=np.float64)[y]
    p_clip = np.clip(probs, 1e-12, 1.0)
    loss = float(-np.sum(one_hot * np.log(p_clip)) / B)
    dlogits = (probs - one_hot) / B
    preds = np.argmax(probs, axis=1)
    return probs, loss, dlogits, preds
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1:
probs = [[0.659001, 0.242433, 0.098566], [0.108604, 0.802479, 0.088917]]
loss = 0.318540, preds = [0, 1]
dlogits = [[-0.170499, 0.121216, 0.049283], [0.054302, -0.09876, 0.044459]]

Example 2 (Extreme logits):
probs = [[0.11731, 0.866813, 0.015876]] loss = 0.142932, preds = [1]
```

**Explanation of the Output:** In Example 1, row 0 assigns `0.659001` to true class `0`, and row 1 assigns `0.802479` to true class `1`, averaging loss to `0.318540`. Notice every row of `dlogits` sums to `0.0` because probabilities and one-hot labels each sum to `1.0`. In Example 2, shifting `[1000, 1002, 998]` by `-1002` gives `[-2, 0, -4]`, producing exact finite probabilities `[0.11731, 0.866813, 0.015876]`.

---

### Problem 14: Numerical Gradient Checking (Finite Differences)
**Difficulty:** Medium | **Level:** Level 3: Multi-Layer Network & Backpropagation

**Concept Note:** A subtle transpose or sign bug in backpropagation silently breaks training. Central finite differences approximate every coordinate derivative via `(f(theta + eps) - f(theta - eps)) / (2 * eps)`. Comparing the analytical gradient vector against the numerical one gives an error `< 1e-7` when backprop is bug-free.

**Problem Statement:** Write `gradient_check(loss_fn, theta, analytical_grad, eps=1e-5)` where `loss_fn(vec)` returns a scalar float. Compute the numerical gradient `num_grad` of same shape as `theta` using central differences and return `(num_grad, rel_error)` where `rel_error = ||grad - num|| / (||grad|| + ||num|| + 1e-12)`.

**Function Signature:**
```python
def gradient_check(loss_fn, theta: np.ndarray, analytical_grad: np.ndarray, eps: float = 1e-5) -> tuple[np.ndarray, float]:
```

**Constraints:**
- `theta` and `analytical_grad` are 1D `float64` arrays of identical length.
- Do not mutate the caller's `theta` array.
- Use central differences `(L(theta + eps*e_i) - L(theta - eps*e_i)) / (2 * eps)`.

**Examples:**
> **Example 1**
> - **Input:** Quadratic loss `f(t) = sum(t^2 * [1, 2, 3])` at `t = [1.5, -2.0, 0.5]` with exact gradient `[3.0, -8.0, 3.0]`
> - **Expected Output:**
> ```text
> num_grad = [3.0, -8.0, 3.0] rel_error = 5.78e-12
> ```

> **Example 2**
> - **Input:** Same function with an intentional bug in coordinate 1 (`[3.0, +8.0, 3.0]` instead of `-8.0`)
> - **Expected Output:**
> ```text
> buggy_g = [3.0, 8.0, 3.0] num_grad = [3.0, -8.0, 3.0] rel_error = 0.883452
> ```

**Hints:**
1. Copy `theta` using `np.copy(theta)` and allocate `num_grad = np.zeros_like(theta)`.
2. Loop over `i` in `range(theta.size)`, perturb `theta_work[i]` by `+eps` and `-eps`, restore `orig`, and store central difference.
3. Compute Euclidean norms with `np.linalg.norm`.

**Shortcut Functions Explained (New in This Problem):**
- **`np.zeros_like(a)`**
  - **What it does:** Creates an all-zero array with the exact same shape and dtype as `a`.
  - **Arguments:** `a` (reference `ndarray`).
  - **Returns (Type & Shape):** `numpy.ndarray` of zeros matching `a.shape` and `a.dtype`.
  - **Small Example:**
    ```python
    import numpy as np
    theta = np.array([[1.0, -2.0], [3.0, 4.0]])
    z = np.zeros_like(theta)
    print(z.shape, z.dtype, z.tolist())
    ```
    **Output:**
    ```text
    (2, 2) float64 [[0.0, 0.0], [0.0, 0.0]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    theta_l = [[1.0, -2.0], [3.0, 4.0]]
    z_man = [[0.0 for _ in row] for row in theta_l]
    print((len(z_man), len(z_man[0])), z_man)
    ```
- **`np.linalg.norm(x)`**
  - **What it does:** Computes the Euclidean L2 vector norm `√(∑ xᵢ²)` (or Frobenius norm for matrices).
  - **Arguments:** `x` (array_like), optional `ord`, `axis`.
  - **Returns (Type & Shape):** `np.float64` scalar (shape `()`) when `axis=None`.
  - **Small Example:**
    ```python
    import numpy as np
    v = np.array([3.0, 4.0])
    n = np.linalg.norm(v)
    print(type(n).__name__, float(n))
    ```
    **Output:**
    ```text
    float64 5.0
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    import math
    v_l = [3.0, 4.0]
    n_man = math.sqrt(sum(val * val for val in v_l))
    print(n_man)
    ```

**Solution:**
```python
import numpy as np

def gradient_check(
    loss_fn, theta: np.ndarray, analytical_grad: np.ndarray, eps: float = 1e-5
) -> tuple[np.ndarray, float]:
    theta_work = np.copy(np.asarray(theta, dtype=np.float64))
    grad = np.asarray(analytical_grad, dtype=np.float64)
    num_grad = np.zeros_like(theta_work)

    for i in range(theta_work.size):
        orig = theta_work[i]
        theta_work[i] = orig + eps
        loss_plus = float(loss_fn(theta_work))
        theta_work[i] = orig - eps
        loss_minus = float(loss_fn(theta_work))
        theta_work[i] = orig
        num_grad[i] = (loss_plus - loss_minus) / (2.0 * eps)

    denom = np.linalg.norm(grad) + np.linalg.norm(num_grad) + 1e-12
    rel_error = float(np.linalg.norm(grad - num_grad) / denom)
    return num_grad, rel_error
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1 (Correct backprop):
num_grad = [3.0, -8.0, 3.0] rel_error = 5.78e-12

Example 2 (Buggy sign caught!):
buggy_g = [3.0, 8.0, 3.0] num_grad = [3.0, -8.0, 3.0] rel_error = 0.883452
```

**Explanation of the Output:** In Example 1, finite differences compute `[3.0, -8.0, 3.0]`, matching exact analytical gradients with relative error `5.78e-12` (`<< 1e-7`), confirming backprop is exact. In Example 2, flipping one gradient sign immediately triggers `rel_error = 0.883452`, catching the bug immediately.

---

### Problem 15: Train a 2-Layer MLP on XOR End-to-End from Scratch
**Difficulty:** Hard | **Level:** Level 3: Multi-Layer Network & Backpropagation

**Concept Note:** Now we wire forward pass, binary cross-entropy loss, backward chain rule (`dense_backward` + `tanh'`), and parameter updates together! Using `tanh` in the hidden layer avoids dead ReLU units on tiny 4-sample XOR, and `zip` pairs every parameter matrix with its gradient during updates.

**Problem Statement:** Write `train_xor_mlp(hidden_dim=8, lr=0.5, epochs=1500, seed=42)` that generates the 4 XOR inputs, initializes `(W1, b1, W2, b2)` with `np.random.default_rng(seed).normal(0, 0.5, size=...)`, trains a `2 -> hidden_dim -> 1` network (`tanh` hidden, `sigmoid` output, BCE loss), and returns `(final_loss, probs, preds)` achieving 100% accuracy (`[0, 1, 1, 0]`).

**Function Signature:**
```python
def train_xor_mlp(hidden_dim: int = 8, lr: float = 0.5, epochs: int = 1500, seed: int = 42) -> tuple[float, np.ndarray, np.ndarray]:
```

**Constraints:**
- Use `np.random.default_rng(seed)` so results are 100% deterministic.
- Update parameters cleanly by iterating `zip(params, grads)`.
- `preds` must equal `np.array([0, 1, 1, 0])` with `final_loss < 0.05`.

**Examples:**
> **Example 1**
> - **Input:** `hidden_dim = 8`, `lr = 0.5`, `epochs = 1500`, `seed = 42`
> - **Expected Output:**
> ```text
> final_loss = 0.002255, probs = [0.000723, 0.997762, 0.997265, 0.003309], preds = [0, 1, 1, 0]
> ```

> **Example 2**
> - **Input:** `hidden_dim = 4`, `lr = 0.8`, `epochs = 1200`, `seed = 7`
> - **Expected Output:**
> ```text
> final_loss = 0.002424, probs = [0.000503, 0.997512, 0.996649, 0.003339], preds = [0, 1, 1, 0]
> ```

**Hints:**
1. Output BCE+Sigmoid gradient is `dZ2 = (A2 - y) / B` (since `B = 4`).
2. Backprop to Layer 2: `dW2 = A1.T @ dZ2`, `db2 = np.sum(dZ2, axis=0, keepdims=True)`, `dA1 = dZ2 @ W2.T`.
3. Backprop through `tanh`: `dZ1 = dA1 * (1.0 - np.square(A1))`, then `dW1 = X.T @ dZ1`, `db1 = np.sum(dZ1, axis=0, keepdims=True)`.

**Shortcut Functions Explained (New in This Problem):**
- **`np.random.default_rng(seed) & rng.normal(loc, scale, size)`**
  - **What it does:** Creates an isolated modern random generator (`Generator`) and samples Gaussian weights without touching global NumPy RNG state.
  - **Arguments:** `seed` (`int`), `loc` (mean `0.0`), `scale` (std dev), `size` (output shape tuple).
  - **Returns (Type & Shape):** `rng`: `numpy.random.Generator`; `rng.normal(...)`: `numpy.ndarray` of shape `size`.
  - **Small Example:**
    ```python
    import numpy as np
    rng = np.random.default_rng(42)
    W = rng.normal(0.0, 0.5, size=(2, 3))
    print(W.shape, np.round(W, 4).tolist())
    ```
    **Output:**
    ```text
    (2, 3) [[0.1524, -0.52, 0.3752], [0.4703, -0.9755, -0.6511]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    import random
    random.seed(42)
    W_man = [[random.gauss(0.0, 0.5) for _ in range(3)] for _ in range(2)]
    print((len(W_man), len(W_man[0])), [[round(v, 4) for v in r] for r in W_man])
    ```
- **`zip(*iterables)`**
  - **What it does:** Pairs corresponding items from multiple lists/tuples side-by-side (`(param_i, grad_i)`) so loops stay clean and index-free.
  - **Arguments:** Two or more iterables (e.g. `params`, `grads`). Stops at the shortest iterable.
  - **Returns (Type & Shape):** `zip` iterator yielding tuples `(item_from_1, item_from_2, ...)`.
  - **Small Example:**
    ```python
    import numpy as np
    params = [np.array([1.0, 2.0]), np.array([0.5])]
    grads = [np.array([0.2, -0.4]), np.array([0.1])]
    for p, g in zip(params, grads):
        p -= 0.5 * g
    print([p.tolist() for p in params])
    ```
    **Output:**
    ```text
    [[0.9, 2.2], [0.45]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    import numpy as np
    params_m = [np.array([1.0, 2.0]), np.array([0.5])]
    grads_m = [np.array([0.2, -0.4]), np.array([0.1])]
    for idx in range(len(params_m)):
        params_m[idx] -= 0.5 * grads_m[idx]
    print([p.tolist() for p in params_m])
    ```

**Solution:**
```python
import numpy as np

def train_xor_mlp(
    hidden_dim: int = 8, lr: float = 0.5, epochs: int = 1500, seed: int = 42
) -> tuple[float, np.ndarray, np.ndarray]:
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([[0.0], [1.0], [1.0], [0.0]])
    B = X.shape[0]

    rng = np.random.default_rng(seed)
    W1 = rng.normal(0.0, 0.5, size=(2, hidden_dim))
    b1 = np.zeros((1, hidden_dim))
    W2 = rng.normal(0.0, 0.5, size=(hidden_dim, 1))
    b2 = np.zeros((1, 1))
    params = [W1, b1, W2, b2]

    final_loss = 0.0
    A2 = np.zeros_like(y)
    for _ in range(epochs):
        Z1 = X @ W1 + b1
        A1 = np.tanh(Z1)
        Z2 = np.clip(A1 @ W2 + b2, -500.0, 500.0)
        A2 = 1.0 / (1.0 + np.exp(-Z2))

        p_clip = np.clip(A2, 1e-12, 1.0 - 1e-12)
        final_loss = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))

        dZ2 = (A2 - y) / B
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)
        dA1 = dZ2 @ W2.T
        dZ1 = dA1 * (1.0 - np.square(A1))
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        grads = [dW1, db1, dW2, db2]
        for p, g in zip(params, grads):
            p -= lr * g

    probs = np.round(A2.ravel(), 6)
    preds = (A2.ravel() >= 0.5).astype(int)
    return round(final_loss, 6), probs, preds
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1:
final_loss = 0.002255, probs = [0.000723, 0.997762, 0.997265, 0.003309], preds = [0, 1, 1, 0]

Example 2:
final_loss = 0.002424, probs = [0.000503, 0.997512, 0.996649, 0.003339], preds = [0, 1, 1, 0]
```

**Explanation of the Output:** Starting from small random Gaussian weights (`seed=42`, `hidden_dim=8`), 1500 gradient descent steps drive XOR BCE loss down to `0.002255`. Final probabilities `[0.000723, 0.997762, 0.997265, 0.003309]` cleanly separate `[0, 1, 1, 0]` with >99.6% confidence.

---

## Level 4: First Project

*Package layers into reusable `DenseLayer` and `SequentialMLP` classes, standardize features without data leakage, slice mini-batches, and train a pure-NumPy classifier on the non-linear Two-Moons dataset.*

### Problem 16: Train/Test Split & Feature Standardization (No Data Leakage)
**Difficulty:** Easy | **Level:** Level 4: First Project

**Concept Note:** Features on wildly different scales (e.g. age `20..60` vs income `30000..150000`) make gradient descent wobble. Standardizing `(X - mean) / std` puts every column near mean `0` and std `1`. Crucially, compute `mean` and `std` ONLY on `X_train`, then apply those exact train stats to `X_test` so test information never leaks into training.

**Problem Statement:** Write `split_and_standardize(X, y, test_ratio=0.2, seed=42)` that shuffles `(X, y)` deterministically with `rng.permutation`, splits into train and test subsets, standardizes features using `X_train` mean & std (replacing `std == 0` with `1.0` via `np.where`), and returns `(X_train_s, X_test_s, y_train, y_test)`.

**Function Signature:**
```python
def split_and_standardize(X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
```

**Constraints:**
- `X` has shape `(N, D)` with `N >= 5`; `y` has shape `(N,)` or `(N, K)`.
- `n_test = max(1, int(round(N * test_ratio)))`.
- Constant columns (`std == 0.0`) must not produce `NaN`.

**Examples:**
> **Example 1**
> - **Input:** `X` with 5 samples x 3 features (col 2 is constant `99.0`), `y = [0, 1, 0, 1, 0]`, `test_ratio = 0.2`, `seed = 42`
> - **Expected Output:**
> ```text
> X_train_s mean = [0.0, 0.0, 0.0] const col = [0.0, 0.0, 0.0, 0.0]
> X_test_s = [[2.2361, 4.5693, 0.0]] y_test = [0]
> ```

> **Example 2**
> - **Input:** `X` with 6 samples x 2 features, `test_ratio = 0.33`, `seed = 0`
> - **Expected Output:**
> ```text
> train shape = (4, 2) test shape = (2, 2) y_test = [1, 0]
> ```

**Hints:**
1. Generate shuffled row indices with `idx = np.random.default_rng(seed).permutation(len(X))`.
2. Split `test_idx = idx[:n_test]` and `train_idx = idx[n_test:]`, then slice `X[train_idx]`.
3. Compute `mu = np.mean(X_tr, axis=0, keepdims=True)` and `sigma = np.where(std == 0.0, 1.0, std)`.

**Shortcut Functions Explained (New in This Problem):**
- **`rng.permutation(n)`**
  - **What it does:** Returns a newly shuffled array containing integers `0 .. n-1` (or a shuffled copy of an array).
  - **Arguments:** `x` (`int` `n` or array_like).
  - **Returns (Type & Shape):** 1D `int64` `numpy.ndarray` of shape `(n,)`.
  - **Small Example:**
    ```python
    import numpy as np
    rng = np.random.default_rng(7)
    idx = rng.permutation(6)
    print(idx.dtype, idx.shape, idx.tolist())
    ```
    **Output:**
    ```text
    int64 (6,) [5, 2, 0, 4, 1, 3]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    import random
    r = random.Random(7)
    idx_man = list(range(6))
    r.shuffle(idx_man)
    print((len(idx_man),), idx_man)
    ```
- **`np.std(a, axis=0, keepdims=True)`**
  - **What it does:** Computes column-wise standard deviation while keeping shape `(1, D)` so `(X - mu) / sigma` broadcasts cleanly.
  - **Arguments:** `a` (ndarray `(N, D)`), `axis=0`, `keepdims=True`, `ddof=0` (population std).
  - **Returns (Type & Shape):** `numpy.ndarray` of shape `(1, D)`.
  - **Small Example:**
    ```python
    import numpy as np
    X = np.array([[10.0, 5.0], [20.0, 5.0], [30.0, 5.0]])
    std = np.std(X, axis=0, keepdims=True)
    print(std.shape, np.round(std, 4).tolist())
    ```
    **Output:**
    ```text
    (1, 2) [[8.165, 0.0]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    import math
    X_l = [[10.0, 5.0], [20.0, 5.0], [30.0, 5.0]]
    N, D = len(X_l), len(X_l[0])
    std_man = [[
        round(math.sqrt(sum((X_l[r][c] - sum(X_l[k][c] for k in range(N)) / N) ** 2 for r in range(N)) / N), 4)
        for c in range(D)
    ]]
    print((1, D), std_man)
    ```

**Solution:**
```python
import numpy as np

def split_and_standardize(
    X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y)
    n = len(X_arr)
    n_test = max(1, int(round(n * test_ratio)))

    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    test_idx, train_idx = idx[:n_test], idx[n_test:]

    X_train, X_test = X_arr[train_idx], X_arr[test_idx]
    y_train, y_test = y_arr[train_idx], y_arr[test_idx]

    mu = np.mean(X_train, axis=0, keepdims=True)
    raw_std = np.std(X_train, axis=0, keepdims=True)
    sigma = np.where(raw_std == 0.0, 1.0, raw_std)

    X_train_s = (X_train - mu) / sigma
    X_test_s = (X_test - mu) / sigma
    return X_train_s, X_test_s, y_train, y_test
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1:
X_train_s mean = [0.0, 0.0, 0.0] const col = [0.0, 0.0, 0.0, 0.0]
X_test_s = [[2.2361, 4.5693, 0.0]] y_test = [0]

Example 2:
train shape = (4, 2) test shape = (2, 2) y_test = [1, 0]
```

**Explanation of the Output:** In Example 1, the 5 rows split into 4 train and 1 test row (`n_test = 1`). `X_train_s` has exact mean `[0.0, 0.0, 0.0]`, and column 2 (constant `99.0`, `std = 0`) cleanly becomes `0.0` everywhere with zero `NaN`s. `X_test_s` scales `[50.0, 16.0, 99.0]` to `[[2.2361, 4.5693, 0.0]]` using strictly the training mean and std.

---

### Problem 17: Mini-Batch Generator with Epoch Shuffling
**Difficulty:** Easy | **Level:** Level 4: First Project

**Concept Note:** Full-batch gradient descent evaluates all `N` samples before one update, which is slow on big datasets. Mini-batch SGD shuffles data every epoch and slices chunks of `batch_size` (e.g. `32` or `64`), letting gradients update frequently while staying vectorized.

**Problem Statement:** Write `create_mini_batches(X, y, batch_size, seed=None)` that optionally shuffles `(X, y)` when `seed` is not `None`, slices consecutive chunks of size `batch_size` (preserving a shorter final remainder batch), and returns `list[tuple[np.ndarray, np.ndarray]]`.

**Function Signature:**
```python
def create_mini_batches(X: np.ndarray, y: np.ndarray, batch_size: int, seed: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
```

**Constraints:**
- `len(X) == len(y) >= 1` and `batch_size >= 1`.
- Every sample appears in exactly one mini-batch per call.
- If `len(X) % batch_size != 0`, the final batch has `len(X) % batch_size` rows.

**Examples:**
> **Example 1**
> - **Input:** `X = np.arange(10).reshape(5, 2)`, `y = np.array([0, 1, 2, 3, 4])`, `batch_size = 2`, `seed = None`
> - **Expected Output:**
> ```text
> batch 0: X=[[0, 1], [2, 3]], y=[0, 1]
>   batch 1: X=[[4, 5], [6, 7]], y=[2, 3]
>   batch 2: X=[[8, 9]], y=[4]
> ```

> **Example 2**
> - **Input:** Same inputs with `batch_size = 2`, `seed = 42`
> - **Expected Output:**
> ```text
> batch 0: X=[[8, 9], [4, 5]], y=[4, 2]
>   batch 1: X=[[6, 7], [2, 3]], y=[3, 1]
>   batch 2: X=[[0, 1]], y=[0]
> ```

**Hints:**
1. If `seed is not None`, shuffle with `perm = np.random.default_rng(seed).permutation(len(X))`.
2. Generate slice start indices with `range(0, len(X), batch_size)`.
3. Use a list comprehension `[(X_work[i:i + batch_size], y_work[i:i + batch_size]) for i in range(...)]`.

**Shortcut Functions Explained (New in This Problem):**
- **`range(start, stop, step)`**
  - **What it does:** Generates integer step offsets `start, start+step, ...` below `stop` cleanly in O(1) memory.
  - **Arguments:** `start` (`int`), `stop` (`int` exclusive), `step` (`int` stride, e.g. `batch_size`).
  - **Returns (Type & Shape):** Lazy `range` sequence of integers.
  - **Small Example:**
    ```python
    offsets = list(range(0, 10, 4))
    print(type(range(0, 10, 4)).__name__, offsets)
    ```
    **Output:**
    ```text
    range [0, 4, 8]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    offsets_man = []
    i = 0
    while i < 10:
        offsets_man.append(i)
        i += 4
    print(offsets_man)
    ```
- **`List comprehension [(X[i:i+bs], y[i:i+bs]) for i in ...]`**
  - **What it does:** Builds a list of `(X_batch, y_batch)` tuples directly in a single readable expression instead of `.append()` loops.
  - **Arguments:** Expression `(item_expr for var in iterable)`.
  - **Returns (Type & Shape):** Python `list` of length `ceil(N / batch_size)`.
  - **Small Example:**
    ```python
    import numpy as np
    X = np.arange(5).reshape(5, 1)
    batches = [X[i:i + 2].ravel().tolist() for i in range(0, len(X), 2)]
    print(len(batches), batches)
    ```
    **Output:**
    ```text
    3 [[0, 1], [2, 3], [4]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    X_l = [[0], [1], [2], [3], [4]]
    batches_man = []
    for i in range(0, len(X_l), 2):
        batches_man.append([r[0] for r in X_l[i:i + 2]])
    print(len(batches_man), batches_man)
    ```

**Solution:**
```python
import numpy as np

def create_mini_batches(
    X: np.ndarray, y: np.ndarray, batch_size: int, seed: int | None = None
) -> list[tuple[np.ndarray, np.ndarray]]:
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    n = len(X_arr)
    if seed is not None:
        perm = np.random.default_rng(seed).permutation(n)
        X_arr, y_arr = X_arr[perm], y_arr[perm]
    return [
        (X_arr[i : i + batch_size], y_arr[i : i + batch_size])
        for i in range(0, n, batch_size)
    ]
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1 (unshuffled):
  batch 0: X=[[0, 1], [2, 3]], y=[0, 1]
  batch 1: X=[[4, 5], [6, 7]], y=[2, 3]
  batch 2: X=[[8, 9]], y=[4]

Example 2 (shuffled, seed=42):
  batch 0: X=[[8, 9], [4, 5]], y=[4, 2]
  batch 1: X=[[6, 7], [2, 3]], y=[3, 1]
  batch 2: X=[[0, 1]], y=[0]
```

**Explanation of the Output:** In Example 1, 5 rows with `batch_size = 2` produce 3 mini-batches of sizes `[2, 2, 1]` in original order. In Example 2 (`seed = 42`), `rng.permutation(5)` shuffles `(X, y)` together so row `[8, 9]` stays paired with label `4`, and `[0, 1]` lands alone in remainder batch 2 paired with label `0`.

---

### Problem 18: Modular DenseLayer & SequentialMLP Container
**Difficulty:** Medium | **Level:** Level 4: First Project

**Concept Note:** Tracking `W1, b1, W2, b2, ...` manually breaks down once networks have 3+ layers. Wrapping each layer into a small `DenseLayer` object that caches its own `X_in` on `forward()` and stores `(dW, db)` on `backward()` lets a `SequentialMLP` loop forward through layers and `reversed(layers)` backward!

**Problem Statement:** Implement `DenseLayer(in_dim, out_dim, activation, seed)` (supporting `'relu'`, `'tanh'`, `'sigmoid'`, `'linear'`) and `SequentialMLP(layers)` with `.forward(X)`, `.backward(dA_out)`, and `.step(lr)` methods.

**Function Signature:**
```python
class DenseLayer:
    def __init__(self, in_dim: int, out_dim: int, activation: str = 'relu', seed: int = 42): ...
class SequentialMLP:
    def forward(self, X: np.ndarray) -> np.ndarray: ...
```

**Constraints:**
- Initialize `W` with `rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(in_dim, out_dim))` for `'relu'`, else `np.sqrt(1.0 / in_dim)`.
- `SequentialMLP.backward(dA_out)` must iterate layers in reverse using `reversed(self.layers)`.
- Do not call any external DL framework; pure NumPy only.

**Examples:**
> **Example 1**
> - **Input:** 3-layer network `SequentialMLP([DenseLayer(4, 8, 'relu', 1), DenseLayer(8, 5, 'tanh', 2), DenseLayer(5, 2, 'linear', 3)])` on `X = np.ones((3, 4))`
> - **Expected Output:**
> ```text
> out1 shape = (3, 2) first row = [0.450333, -1.060508]
> ```

> **Example 2**
> - **Input:** Run `.backward(np.ones((3, 2)) / 3.0)` and `.step(0.1)`, checking weight update norms
> - **Expected Output:**
> ```text
> grad_in shape = (3, 4) layer0 ||dW|| delta = 0.136886
> out2 first row = [0.033912, -2.15612]
> ```

**Hints:**
1. Store `self.X_in`, `self.Z`, and `self.A` inside `DenseLayer.forward(X)`.
2. In `DenseLayer.backward(dA)`, convert `dA` to `dZ` using the activation derivative, compute `self.dW = self.X_in.T @ dZ`, `self.db = np.sum(dZ, axis=0, keepdims=True)`, and return `dZ @ self.W.T`.
3. In `SequentialMLP.step(lr)`, update `self.W -= lr * self.dW` and `self.b -= lr * self.db` on each layer.

**Shortcut Functions Explained (New in This Problem):**
- **`reversed(sequence)`**
  - **What it does:** Returns a reverse iterator over any list/tuple in O(1) extra memory without copying the list like `seq[::-1]`.
  - **Arguments:** `sequence` (any reversible object such as `list` or `tuple`).
  - **Returns (Type & Shape):** Reverse iterator yielding items from last to first.
  - **Small Example:**
    ```python
    layers = ['L1_Dense', 'L2_Dense', 'L3_Out']
    back_order = [name for name in reversed(layers)]
    print(type(reversed(layers)).__name__, back_order)
    ```
    **Output:**
    ```text
    list_reverseiterator ['L3_Out', 'L2_Dense', 'L1_Dense']
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    layers_m = ['L1_Dense', 'L2_Dense', 'L3_Out']
    back_man = []
    i = len(layers_m) - 1
    while i >= 0:
        back_man.append(layers_m[i])
        i -= 1
    print(back_man)
    ```

**Solution:**
```python
import numpy as np

class DenseLayer:
    def __init__(self, in_dim: int, out_dim: int, activation: str = "relu", seed: int = 42):
        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / in_dim) if activation == "relu" else np.sqrt(1.0 / in_dim)
        self.W = rng.normal(0.0, scale, size=(in_dim, out_dim))
        self.b = np.zeros((1, out_dim), dtype=np.float64)
        self.activation = activation
        self.X_in = None
        self.Z = None
        self.A = None
        self.dW = None
        self.db = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.X_in = np.asarray(X, dtype=np.float64)
        self.Z = self.X_in @ self.W + self.b
        if self.activation == "relu":
            self.A = np.maximum(0.0, self.Z)
        elif self.activation == "tanh":
            self.A = np.tanh(self.Z)
        elif self.activation == "sigmoid":
            z_s = np.clip(self.Z, -500.0, 500.0)
            self.A = 1.0 / (1.0 + np.exp(-z_s))
        elif self.activation == "linear":
            self.A = self.Z
        else:
            raise ValueError(f"Unknown activation: {self.activation}")
        return self.A

    def backward(self, dA: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            dZ = dA * (self.Z > 0.0).astype(np.float64)
        elif self.activation == "tanh":
            dZ = dA * (1.0 - np.square(self.A))
        elif self.activation == "sigmoid":
            dZ = dA * self.A * (1.0 - self.A)
        elif self.activation == "linear":
            dZ = dA
        self.dW = self.X_in.T @ dZ
        self.db = np.sum(dZ, axis=0, keepdims=True)
        return dZ @ self.W.T


class SequentialMLP:
    def __init__(self, layers: list[DenseLayer]):
        self.layers = layers

    def forward(self, X: np.ndarray) -> np.ndarray:
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        grad = d_out
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def step(self, lr: float) -> None:
        for layer in self.layers:
            layer.W -= lr * layer.dW
            layer.b -= lr * layer.db
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1 (Forward):
out1 shape = (3, 2) first row = [0.450333, -1.060508]

Example 2 (Backward + Step):
grad_in shape = (3, 4) layer0 ||dW|| delta = 0.136886
out2 first row = [0.033912, -2.15612]
```

**Explanation of the Output:** In Example 1, `SequentialMLP` chains `4 -> 8 -> 5 -> 2`, outputting `(3, 2)` with first row `[0.450333, -1.060508]`. In Example 2, `backward` walks `reversed(layers)` to return `grad_in` of shape `(3, 4)` matching input `X_in`, and `step(0.1)` nudges Layer 0 weights by `0.136886`, shifting the network's output to `[0.033912, -2.15612]`.

---

### Problem 19: First End-to-End Project: Non-Linear Two-Moons Classifier
**Difficulty:** Hard | **Level:** Level 4: First Project

**Concept Note:** Now put Level 1-4 together into a complete pure-NumPy ML pipeline! Two interleaving crescent moons cannot be separated by any straight line. Generating data with `np.linspace`, `np.cos`, `np.sin`, splitting/standardizing (Problem 16), creating mini-batches (Problem 17), and training a 3-layer `SequentialMLP` (Problem 18) achieves >96% test accuracy.

**Problem Statement:** Write `make_moons_numpy(n_samples=400, noise=0.12, seed=42)` and `train_moons_project(seed=42)` that builds a `2 -> 16 -> 16 -> 1` ReLU+Linear network (passing linear logits into stable sigmoid + BCE loss), trains with mini-batch SGD (`batch_size=32`, `lr=0.1`, `epochs=120`), and returns `(train_acc, test_acc, loss_snapshots)`.

**Function Signature:**
```python
def make_moons_numpy(n_samples: int = 400, noise: float = 0.12, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
def train_moons_project(seed: int = 42) -> tuple[float, float, list[tuple[int, float]]]:
```

**Constraints:**
- Build the two-moons dataset in pure NumPy (no `sklearn.datasets.make_moons`).
- Fit standardization strictly on `X_train` and evaluate on `X_test`.
- Must achieve `test_acc >= 0.95`.

**Examples:**
> **Example 1**
> - **Input:** `make_moons_numpy(n_samples=10, noise=0.0, seed=42)` (checking moon geometry & shapes)
> - **Expected Output:**
> ```text
> X[:3] = [[1.0, 0.0], [0.7071, 0.7071], [0.0, 1.0]] y = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
> ```

> **Example 2**
> - **Input:** `train_moons_project(seed=42)` (full 120-epoch mini-batch training run)
> - **Expected Output:**
> ```text
> loss_snapshots = [(0, 0.35716), (30, 0.14426), (60, 0.04475), (90, 0.01763), (119, 0.00993)]
> train_acc = 1.0000 (100.0%), test_acc = 0.9750 (97.5%)
> ```

**Hints:**
1. Upper moon: `(cos(theta), sin(theta))`; lower moon: `(1 - cos(theta), 0.5 - sin(theta))` for `theta` in `[0, pi]`.
2. Notice keeping the final layer `'linear'` lets us compute `probs = sigmoid(logits)` and `d_logits = (probs - yb) / len(xb)` directly—no redundant sigmoid derivative!
3. Log `(epoch, train_loss)` every 30 epochs and on the last epoch.

**Shortcut Functions Explained (New in This Problem):**
- **`np.linspace(start, stop, num)`**
  - **What it does:** Generates `num` evenly spaced floating-point values from `start` through `stop` (inclusive by default).
  - **Arguments:** `start` (`float`), `stop` (`float`), `num` (`int` count), `endpoint=True`.
  - **Returns (Type & Shape):** 1D `float64` `numpy.ndarray` of shape `(num,)`.
  - **Small Example:**
    ```python
    import numpy as np
    angles = np.linspace(0.0, np.pi, 5)
    print(angles.shape, np.round(angles, 4).tolist())
    ```
    **Output:**
    ```text
    (5,) [0.0, 0.7854, 1.5708, 2.3562, 3.1416]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    import math
    n = 5
    angles_man = [round(0.0 + i * (math.pi - 0.0) / (n - 1), 4) for i in range(n)]
    print((len(angles_man),), angles_man)
    ```
- **`np.column_stack(tup) & np.vstack(tup)`**
  - **What it does:** `column_stack` pairs 1D `(N,)` coordinate vectors into `(N, 2)` columns; `vstack` stacks `(N, 2)` clouds vertically into `(2N, 2)`.
  - **Arguments:** `tup`: sequence/tuple of NumPy arrays.
  - **Returns (Type & Shape):** 2D `numpy.ndarray` (`(N, K)` for `column_stack`, `(sum_rows, K)` for `vstack`).
  - **Small Example:**
    ```python
    import numpy as np
    x = np.array([1.0, 2.0]); y = np.array([3.0, 4.0])
    top = np.column_stack([x, y])
    bot = np.column_stack([-x, -y])
    both = np.vstack([top, bot])
    print(top.shape, both.shape, both.tolist())
    ```
    **Output:**
    ```text
    (2, 2) (4, 2) [[1.0, 3.0], [2.0, 4.0], [-1.0, -3.0], [-2.0, -4.0]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    x_l, y_l = [1.0, 2.0], [3.0, 4.0]
    top_m = [[x_l[i], y_l[i]] for i in range(len(x_l))]
    bot_m = [[-x_l[i], -y_l[i]] for i in range(len(x_l))]
    both_m = top_m + bot_m
    print((len(top_m), 2), (len(both_m), 2), both_m)
    ```
- **`np.concatenate(arrays, axis=0)`**
  - **What it does:** Joins multiple arrays end-to-end along an existing axis (here gluing `[0, 0, ...]` and `[1, 1, ...]` label vectors).
  - **Arguments:** `arrays` (sequence of arrays with matching non-concat shapes), `axis` (`int`, default `0`).
  - **Returns (Type & Shape):** `numpy.ndarray` with summed length along `axis`.
  - **Small Example:**
    ```python
    import numpy as np
    y0 = np.zeros(3, dtype=int); y1 = np.ones(2, dtype=int)
    y = np.concatenate([y0, y1])
    print(y.shape, y.tolist())
    ```
    **Output:**
    ```text
    (5,) [0, 0, 0, 1, 1]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    y_man = [0, 0, 0] + [1, 1]
    print((len(y_man),), y_man)
    ```

**Solution:**
```python
# Reuses from earlier problems: split_and_standardize (Problem 16), create_mini_batches (Problem 17), DenseLayer, SequentialMLP (Problem 18)
import numpy as np

def make_moons_numpy(n_samples: int = 400, noise: float = 0.12, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_each = n_samples // 2
    t1 = np.linspace(0.0, np.pi, n_each)
    t2 = np.linspace(0.0, np.pi, n_samples - n_each)

    moon_0 = np.column_stack([np.cos(t1), np.sin(t1)])
    moon_1 = np.column_stack([1.0 - np.cos(t2), 0.5 - np.sin(t2)])
    X = np.vstack([moon_0, moon_1]) + rng.normal(0.0, noise, size=(n_samples, 2))
    y = np.concatenate([np.zeros(n_each, dtype=int), np.ones(n_samples - n_each, dtype=int)])
    return X, y

def train_moons_project(seed: int = 42) -> tuple[float, float, list[tuple[int, float]]]:
    X, y = make_moons_numpy(n_samples=400, noise=0.12, seed=seed)
    X_tr, X_te, y_tr, y_te = split_and_standardize(X, y, test_ratio=0.2, seed=seed)

    model = SequentialMLP([
        DenseLayer(2, 16, activation="relu", seed=seed + 1),
        DenseLayer(16, 16, activation="relu", seed=seed + 2),
        DenseLayer(16, 1, activation="linear", seed=seed + 3),
    ])

    def _sig_probs(logits: np.ndarray) -> np.ndarray:
        z = np.clip(logits, -500.0, 500.0)
        return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))

    snapshots = []
    epochs = 120
    for ep in range(epochs):
        batches = create_mini_batches(X_tr, y_tr.reshape(-1, 1), batch_size=32, seed=seed + ep)
        for xb, yb in batches:
            logits = model.forward(xb)
            probs = _sig_probs(logits)
            d_logits = (probs - yb) / len(xb)
            model.backward(d_logits)
            model.step(lr=0.1)

        if ep % 30 == 0 or ep == epochs - 1:
            p_all = np.clip(_sig_probs(model.forward(X_tr)), 1e-12, 1.0 - 1e-12)
            yt = y_tr.reshape(-1, 1)
            loss = float(-np.mean(yt * np.log(p_all) + (1.0 - yt) * np.log(1.0 - p_all)))
            snapshots.append((ep, round(loss, 5)))

    tr_preds = (_sig_probs(model.forward(X_tr)).ravel() >= 0.5).astype(int)
    te_preds = (_sig_probs(model.forward(X_te)).ravel() >= 0.5).astype(int)
    train_acc = float(np.mean(tr_preds == y_tr))
    test_acc = float(np.mean(te_preds == y_te))
    return round(train_acc, 4), round(test_acc, 4), snapshots
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1 (Moon shapes):
X[:3] = [[1.0, 0.0], [0.7071, 0.7071], [0.0, 1.0]] y = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]

Example 2 (Full Two-Moons Project):
loss_snapshots = [(0, 0.35716), (30, 0.14426), (60, 0.04475), (90, 0.01763), (119, 0.00993)]
train_acc = 1.0000 (100.0%), test_acc = 0.9750 (97.5%)
```

![Figure 1 (Problem 19): Learned non-linear Two-Moons decision boundary (97.5% test accuracy) and training BCE loss curve.](assets/wb_moons_boundary.png)

**Explanation of the Output:** In Example 1, the first 3 points trace a semicircle `(1, 0) -> (0.7071, 0.7071) -> (0, 1)` labeled `0`, followed by the inverted lower crescent labeled `1`. In Example 2, pure-NumPy mini-batch SGD drives BCE loss from `0.35716` at epoch 0 down to `0.00993` at epoch 119, reaching `100.0%` training accuracy and `97.5%` unseen test accuracy on the curved non-linear boundary!

---

## Level 5: Bigger Projects

*Scale to real tabular DataFrames (`pd.get_dummies`), multi-class confusion matrices & macro-F1, the 3-class Wine cultivar dataset, and 10-class 8x8 Handwritten Digits recognition.*

### Problem 20: Tabular Feature Encoding with pd.get_dummies
**Difficulty:** Easy | **Level:** Level 5: Bigger Projects

**Concept Note:** Real tables mix continuous columns (`age`, `salary`) with text categories (`city='Delhi'`, `'London'`). Neural networks only multiply numbers, so `pd.get_dummies(df, ...)` expands each categorical column into binary `0/1` indicator columns before converting the DataFrame into a `float64` NumPy matrix.

**Problem Statement:** Write `encode_tabular_df(df, cat_cols, target_col)` using `pd.get_dummies(df, columns=cat_cols, dtype=np.float64)` (often casually called `df.get_dummies`—note it lives on `pd`, not `df`), separate `target_col` as `y`, and return `(X, y, feature_names)` where `X` is a `(N, D)` `float64` array and `y` is a `(N,)` `int` array.

**Function Signature:**
```python
def encode_tabular_df(df: pd.DataFrame, cat_cols: list[str], target_col: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
```

**Constraints:**
- `df` contains numeric columns, string columns in `cat_cols`, and integer `target_col`.
- Sort dummy columns deterministically (`pd.get_dummies` preserves column expansion order, so keep sorted or explicit).
- `X.dtype == np.float64` and `y.dtype == int`.

**Examples:**
> **Example 1**
> - **Input:** Applicant DataFrame (`age`, `income`, `plan=['basic','pro','pro','free']`, `bought=[0,1,1,0]`)
> - **Expected Output:**
> ```text
> feature_names = ['age', 'income', 'plan_basic', 'plan_free', 'plan_pro']
> X shape = (4, 5) X[0] = [21.0, 30.0, 1.0, 0.0, 0.0] y = [0, 1, 1, 0]
> ```

> **Example 2**
> - **Input:** Two categorical columns (`color`, `size`) with target `label`
> - **Expected Output:**
> ```text
> feature_names = ['weight', 'color_blue', 'color_red', 'size_L', 'size_M', 'size_S']
> X[1] = [2.5, 1.0, 0.0, 1.0, 0.0, 0.0] y = [0, 2, 1]
> ```

**Hints:**
1. Pop or drop `target_col` first: `y = df[target_col].to_numpy(dtype=int)`, `feat_df = df.drop(columns=[target_col])`.
2. Encode with `encoded = pd.get_dummies(feat_df, columns=cat_cols, dtype=np.float64)`.
3. Extract `X = encoded.to_numpy(dtype=np.float64)` and `list(encoded.columns)`.

**Shortcut Functions Explained (New in This Problem):**
- **`pd.get_dummies(data, columns=..., dtype=np.float64)  [commonly called 'df.get_dummies']`**
  - **What it does:** One-hot encodes specified categorical columns of a DataFrame into `0.0/1.0` indicator columns. Note: it is a top-level `pandas` function `pd.get_dummies(df, ...)`, not a `df` method.
  - **Arguments:** `data` (`DataFrame`), `columns` (list of col names), `drop_first` (`bool`), `dtype` (use `np.float64` or `float`, since pandas >=2 defaults to `bool`).
  - **Returns (Type & Shape):** `pandas.DataFrame` of shape `(N, D_expanded)`.
  - **Small Example:**
    ```python
    import pandas as pd, numpy as np
    df = pd.DataFrame({'age': [22, 35, 29], 'city': ['NY', 'SF', 'NY']})
    enc = pd.get_dummies(df, columns=['city'], dtype=np.float64)
    print(type(enc).__name__, enc.shape, list(enc.columns))
    print(enc.to_numpy().tolist())
    ```
    **Output:**
    ```text
    DataFrame (3, 3) ['age', 'city_NY', 'city_SF']
    [[22.0, 1.0, 0.0], [35.0, 0.0, 1.0], [29.0, 1.0, 0.0]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    rows = [{'age': 22, 'city': 'NY'}, {'age': 35, 'city': 'SF'}, {'age': 29, 'city': 'NY'}]
    cats = sorted(set(r['city'] for r in rows))
    cols = ['age'] + [f'city_{c}' for c in cats]
    mat = [[float(r['age'])] + [1.0 if r['city'] == c else 0.0 for c in cats] for r in rows]
    print((len(mat), len(cols)), cols, mat)
    ```
- **`df.drop(columns=...) & df.to_numpy(dtype=...)`**
  - **What it does:** `drop(columns=...)` removes target/unused columns cleanly without mutating `df`; `to_numpy()` converts the DataFrame into a raw NumPy array.
  - **Arguments:** `columns` (`list[str]`); `dtype` (target NumPy dtype like `np.float64`).
  - **Returns (Type & Shape):** `drop`: `DataFrame`; `to_numpy`: `numpy.ndarray` of shape `(N, D)`.
  - **Small Example:**
    ```python
    import pandas as pd, numpy as np
    df = pd.DataFrame({'a': [1, 2], 'b': [3, 4], 'y': [0, 1]})
    X = df.drop(columns=['y']).to_numpy(dtype=np.float64)
    print(type(X).__name__, X.shape, X.dtype, X.tolist())
    ```
    **Output:**
    ```text
    ndarray (2, 2) float64 [[1.0, 3.0], [2.0, 4.0]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    tbl = [[1, 3, 0], [2, 4, 1]]
    X_man = [[float(row[0]), float(row[1])] for row in tbl]
    print((len(X_man), 2), X_man)
    ```

**Solution:**
```python
import numpy as np
import pandas as pd

def encode_tabular_df(
    df: pd.DataFrame, cat_cols: list[str], target_col: str
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    y = df[target_col].to_numpy(dtype=int)
    feat_df = df.drop(columns=[target_col])
    encoded = pd.get_dummies(feat_df, columns=cat_cols, dtype=np.float64)
    X = encoded.to_numpy(dtype=np.float64)
    return X, y, list(encoded.columns)
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1:
feature_names = ['age', 'income', 'plan_basic', 'plan_free', 'plan_pro']
X shape = (4, 5) X[0] = [21.0, 30.0, 1.0, 0.0, 0.0] y = [0, 1, 1, 0]

Example 2:
feature_names = ['weight', 'color_blue', 'color_red', 'size_L', 'size_M', 'size_S']
X[1] = [2.5, 1.0, 0.0, 1.0, 0.0, 0.0] y = [0, 2, 1]
```

**Explanation of the Output:** In Example 1, `plan` had 3 unique strings (`basic`, `free`, `pro`), so `pd.get_dummies` expanded 2 numeric columns + 3 dummy columns = 5 features (`shape=(4, 5)`). Row 0 has `plan='basic'`, encoded as `[21.0, 30.0, 1.0, 0.0, 0.0]`. In Example 2, two categorical columns expand to `1 + 2 + 3 = 6` features (`float64`).

---

### Problem 21: Multi-Class Confusion Matrix & Per-Class F1 Scores
**Difficulty:** Medium | **Level:** Level 5: Bigger Projects

**Concept Note:** On imbalanced multi-class datasets, accuracy alone hides failures on rare classes. A `(C, C)` confusion matrix counts `cm[true, pred]` pairs, where the diagonal holds true positives `TP`, row sums hold actual counts, and column sums hold predicted counts.

**Problem Statement:** Write `confusion_and_f1(y_true, y_pred, n_classes)` using pure NumPy (`np.bincount` + `np.diag`) returning `(cm, precision, recall, macro_f1)`.

**Function Signature:**
```python
def confusion_and_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
```

**Constraints:**
- `y_true` and `y_pred` are 1D integer arrays with values in `0 .. n_classes - 1`.
- Guard division by zero when a class has zero predicted or true instances.
- `cm` has shape `(n_classes, n_classes)` and `int` dtype.

**Examples:**
> **Example 1**
> - **Input:** `y_true = [0, 0, 1, 1, 2, 2]`, `y_pred = [0, 1, 1, 1, 2, 0]`, `n_classes = 3`
> - **Expected Output:**
> ```text
> cm = [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
> precision = [0.5, 0.6667, 1.0] recall = [0.5, 1.0, 0.5] macro_f1 = 0.6556
> ```

> **Example 2**
> - **Input:** Perfect predictions `[0, 1, 2, 0, 1, 2]` (`n_classes = 3`)
> - **Expected Output:**
> ```text
> cm = [[2, 0, 0], [0, 2, 0], [0, 0, 2]] macro_f1 = 1.0
> ```

**Hints:**
1. Encode each `(true, pred)` pair as one integer `y_true * n_classes + y_pred`, pass to `np.bincount(..., minlength=n_classes**2)`, and `.reshape(n_classes, n_classes)`!
2. True positives are `tp = np.diag(cm)`.
3. Precision divides `tp` by `np.sum(cm, axis=0)`; recall divides `tp` by `np.sum(cm, axis=1)`.

**Shortcut Functions Explained (New in This Problem):**
- **`np.bincount(x, minlength=0)`**
  - **What it does:** Counts occurrences of each non-negative integer value `0..max` in a 1D integer array in C speed.
  - **Arguments:** `x` (1D non-negative int array), `minlength` (minimum length of output histogram).
  - **Returns (Type & Shape):** 1D `int64` `numpy.ndarray` of length `>= minlength`.
  - **Small Example:**
    ```python
    import numpy as np
    y_t = np.array([0, 1, 1, 2]); y_p = np.array([0, 1, 0, 2])
    cm = np.bincount(y_t * 3 + y_p, minlength=9).reshape(3, 3)
    print(cm.shape, cm.tolist())
    ```
    **Output:**
    ```text
    (3, 3) [[1, 0, 0], [1, 1, 0], [0, 0, 1]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    y_tm, y_pm = [0, 1, 1, 2], [0, 1, 0, 2]
    cm_man = [[0]*3 for _ in range(3)]
    for t, p in zip(y_tm, y_pm):
        cm_man[t][p] += 1
    print((3, 3), cm_man)
    ```
- **`np.diag(v)`**
  - **What it does:** Extracts the main diagonal entries `[v[0,0], v[1,1], ...]` from a 2D square matrix.
  - **Arguments:** `v` (2D `ndarray` `(C, C)`).
  - **Returns (Type & Shape):** 1D `numpy.ndarray` of shape `(C,)`.
  - **Small Example:**
    ```python
    import numpy as np
    cm = np.array([[5, 1], [2, 8]])
    tp = np.diag(cm)
    print(tp.shape, tp.tolist())
    ```
    **Output:**
    ```text
    (2,) [5, 8]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    cm_m = [[5, 1], [2, 8]]
    tp_man = [cm_m[i][i] for i in range(len(cm_m))]
    print((len(tp_man),), tp_man)
    ```

**Solution:**
```python
import numpy as np

def confusion_and_f1(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    cm = np.bincount(yt * n_classes + yp, minlength=n_classes * n_classes).reshape(n_classes, n_classes)

    tp = np.diag(cm).astype(np.float64)
    pred_pos = np.sum(cm, axis=0).astype(np.float64)
    actual_pos = np.sum(cm, axis=1).astype(np.float64)

    precision = np.where(pred_pos > 0, tp / np.where(pred_pos > 0, pred_pos, 1.0), 0.0)
    recall = np.where(actual_pos > 0, tp / np.where(actual_pos > 0, actual_pos, 1.0), 0.0)
    denom = precision + recall
    f1 = np.where(denom > 0, 2.0 * precision * recall / np.where(denom > 0, denom, 1.0), 0.0)
    macro_f1 = float(np.mean(f1))
    return cm, np.round(precision, 4), np.round(recall, 4), round(macro_f1, 4)
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1:
cm = [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
precision = [0.5, 0.6667, 1.0] recall = [0.5, 1.0, 0.5] macro_f1 = 0.6556

Example 2:
cm = [[2, 0, 0], [0, 2, 0], [0, 0, 2]] macro_f1 = 1.0
```

**Explanation of the Output:** In Example 1, row 0 of `cm` is `[1, 1, 0]` (one class-0 sample predicted as `0`, one mispredicted as `1`). Class `1` was never missed (`recall = 1.0`) while class `2` had zero false positives (`precision = 1.0`), averaging to `macro_f1 = 0.6556`. In Example 2, all entries sit on the diagonal `[[2,0,0],[0,2,0],[0,0,2]]`, giving `macro_f1 = 1.0`.

---

### Problem 22: Bigger Project 1: Multi-Class Wine Classifier with Tabular Dummies
**Difficulty:** Hard | **Level:** Level 5: Bigger Projects

**Concept Note:** The UCI Wine dataset has 178 samples, 13 chemical features with wildly different units (proline up to `1680` vs nonflavanoid phenols `0.13`), and 3 cultivar classes. Adding a categorical alcohol-tier column encoded via `pd.get_dummies`, standardizing features, and training a `16 -> 32 -> 3` Softmax MLP hits >97% test accuracy.

**Problem Statement:** Write `train_wine_classifier(seed=42)` that loads `sklearn.datasets.load_wine()` into a `pandas.DataFrame`, adds categorical `alcohol_tier` (`'low'`, `'mid'`, `'high'` via `pd.cut`), encodes with `encode_tabular_df` (Problem 20), splits & standardizes (Problem 16), trains a `D -> 32 -> 3` Softmax MLP (`epochs=150, lr=0.05, batch_size=16`), and returns `(test_acc, macro_f1, confusion_matrix, class_counts)`.

**Function Signature:**
```python
def train_wine_classifier(seed: int = 42) -> tuple[float, float, np.ndarray, dict]:
```

**Constraints:**
- Do NOT use `sklearn` classifiers—only `sklearn.datasets.load_wine()` for data loading.
- Train strictly with your NumPy `SequentialMLP` + `softmax_cross_entropy`.
- Achieve `test_acc >= 0.94`.

**Examples:**
> **Example 1**
> - **Input:** `train_wine_classifier(seed=42)`
> - **Expected Output:**
> ```text
> class_counts = {0: 59, 1: 71, 2: 48}
> test_acc = 1.0000, macro_f1 = 1.0000
> confusion_matrix = [[15, 0, 0], [0, 12, 0], [0, 0, 9]]
> ```

> **Example 2**
> - **Input:** `train_wine_classifier(seed=7)` (checking stability across another split seed)
> - **Expected Output:**
> ```text
> test_acc = 0.9722, macro_f1 = 0.9691
> confusion_matrix = [[14, 0, 0], [0, 9, 1], [0, 0, 12]]
> ```

**Hints:**
1. Check class balance first using `np.unique(y, return_counts=True)`.
2. Output layer has 3 `'linear'` logits passed into `softmax_cross_entropy(logits, yb)`.
3. Evaluate on `X_test_s` using `np.argmax(logits, axis=1)` and `confusion_and_f1`.

**Shortcut Functions Explained (New in This Problem):**
- **`pd.cut(x, bins, labels=...)`**
  - **What it does:** Buckets a continuous numeric Series into discrete categorical interval labels (ready for `pd.get_dummies`).
  - **Arguments:** `x` (1D Series/array), `bins` (`int` count or edge list), `labels` (category names).
  - **Returns (Type & Shape):** `pandas.Series` (Categorical dtype) of length `N`.
  - **Small Example:**
    ```python
    import pandas as pd
    alc = pd.Series([11.5, 12.8, 14.2])
    tiers = pd.cut(alc, bins=[0, 12.5, 13.5, 20], labels=['low', 'mid', 'high'])
    print(type(tiers).__name__, tiers.astype(str).tolist())
    ```
    **Output:**
    ```text
    Series ['low', 'mid', 'high']
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    alc_l = [11.5, 12.8, 14.2]
    tiers_man = ['low' if a <= 12.5 else ('mid' if a <= 13.5 else 'high') for a in alc_l]
    print(tiers_man)
    ```
- **`np.unique(ar, return_counts=True)`**
  - **What it does:** Finds sorted unique class IDs in an array along with the sample count of each class.
  - **Arguments:** `ar` (array_like), `return_counts=True`.
  - **Returns (Type & Shape):** Tuple `(unique_values, counts)` of two 1D `ndarray`s.
  - **Small Example:**
    ```python
    import numpy as np
    y = np.array([2, 0, 1, 2, 0, 2])
    vals, cnts = np.unique(y, return_counts=True)
    print(vals.tolist(), cnts.tolist())
    ```
    **Output:**
    ```text
    [0, 1, 2] [2, 1, 3]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    y_l = [2, 0, 1, 2, 0, 2]
    count_map = {}
    for v in y_l:
        count_map[v] = count_map.get(v, 0) + 1
    vals_m = sorted(count_map.keys())
    cnts_m = [count_map[k] for k in vals_m]
    print(vals_m, cnts_m)
    ```

**Solution:**
```python
# Reuses from earlier problems: softmax_cross_entropy (Problem 13), split_and_standardize (Problem 16), create_mini_batches (Problem 17), DenseLayer, SequentialMLP (Problem 18), encode_tabular_df (Problem 20), confusion_and_f1 (Problem 21)
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine

def train_wine_classifier(seed: int = 42) -> tuple[float, float, np.ndarray, dict]:
    wine = load_wine()
    df = pd.DataFrame(wine.data, columns=wine.feature_names)
    df["alcohol_tier"] = pd.cut(
        df["alcohol"], bins=[0.0, 12.5, 13.5, 20.0], labels=["low", "mid", "high"]
    ).astype(str)
    df["target"] = wine.target

    X, y, _ = encode_tabular_df(df, ["alcohol_tier"], "target")
    u_vals, u_cnts = np.unique(y, return_counts=True)
    class_counts = {int(k): int(v) for k, v in zip(u_vals, u_cnts)}

    X_tr, X_te, y_tr, y_te = split_and_standardize(X, y, test_ratio=0.2, seed=seed)
    model = SequentialMLP([
        DenseLayer(X_tr.shape[1], 32, activation="relu", seed=seed + 1),
        DenseLayer(32, 3, activation="linear", seed=seed + 2),
    ])

    for ep in range(150):
        for xb, yb in create_mini_batches(X_tr, y_tr, batch_size=16, seed=seed + ep):
            logits = model.forward(xb)
            _, _, dlogits, _ = softmax_cross_entropy(logits, yb)
            model.backward(dlogits)
            model.step(lr=0.05)

    test_logits = model.forward(X_te)
    _, _, _, preds = softmax_cross_entropy(test_logits, y_te)
    test_acc = float(np.mean(preds == y_te))
    cm, _, _, macro_f1 = confusion_and_f1(y_te, preds, n_classes=3)
    return round(test_acc, 4), macro_f1, cm, class_counts
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1 (seed=42):
class_counts = {0: 59, 1: 71, 2: 48}
test_acc = 1.0000, macro_f1 = 1.0000
confusion_matrix = [[15, 0, 0], [0, 12, 0], [0, 0, 9]]

Example 2 (seed=7):
test_acc = 0.9722, macro_f1 = 0.9691
confusion_matrix = [[14, 0, 0], [0, 9, 1], [0, 0, 12]]
```

**Explanation of the Output:** The Wine dataset contains `{0: 59, 1: 71, 2: 48}` samples across 3 cultivars, expanded to 16 numeric+dummy features. After standardization and 150 epochs of mini-batch SGD, the pure-NumPy MLP achieves `test_acc = 1.0000` (`macro_f1 = 1.0000`) on `seed=42` with diagonal confusion matrix `[[15,0,0],[0,12,0],[0,0,9]]`, and `97.22%` (`macro_f1 = 0.9691`, only 1 error) on `seed=7`.

---

### Problem 23: Bigger Project 2: Handwritten Digits Classifier (8x8 Images -> 10 Classes)
**Difficulty:** Hard | **Level:** Level 5: Bigger Projects

**Concept Note:** Now scale up to real image classification: `load_digits()` contains 1,797 grayscale `8x8` handwritten digits (`0..9`), flattened into 64 pixel intensities in `[0, 16]`. Dividing pixels by `16.0` normalizes inputs into `[0, 1]`, and a pure-NumPy `64 -> 64 -> 32 -> 10` ReLU+Softmax MLP learns to recognize digits at >96% test accuracy.

**Problem Statement:** Write `train_digits_mlp(epochs=80, batch_size=64, lr=0.15, seed=42)` using `sklearn.datasets.load_digits()` data normalized by `/ 16.0`, split 80/20, trained with `SequentialMLP([64->64->32->10])`, and returning `(test_acc, macro_f1, history, top2_sample)` where `top2_sample` uses `np.argsort` to show the top-2 predicted digits and probabilities for test image 0.

**Function Signature:**
```python
def train_digits_mlp(epochs: int = 80, batch_size: int = 64, lr: float = 0.15, seed: int = 42) -> tuple[float, float, list[tuple[int, float, float]], dict]:
```

**Constraints:**
- Normalize `X` by dividing by `16.0` (do NOT standardize pixel columns individually so background zero pixels stay `0.0`).
- Track `(epoch, train_loss, test_acc)` every 20 epochs and at the final epoch.
- Must achieve `test_acc >= 0.95` in pure NumPy.

**Examples:**
> **Example 1**
> - **Input:** `train_digits_mlp(epochs=80, batch_size=64, lr=0.15, seed=42)`
> - **Expected Output:**
> ```text
> test_acc = 0.9694 (96.94%), macro_f1 = 0.9693
> history (epoch, train_loss, test_acc) = [(0, 1.5304, 0.6184), (20, 0.1139, 0.9443), (40, 0.0296, 0.9694), (60, 0.0201, 0.9805), (79, 0.009, 0.9694)]
> ```

> **Example 2**
> - **Input:** Inspecting `history` convergence and test sample #0 top-2 prediction confidence
> - **Expected Output:**
> ```text
> top2_sample = {'true_digit': 2, 'top2_digits': [2, 3], 'top2_probs': [0.9991, 0.0005]}
> ```

**Hints:**
1. Shuffle `(X, y)` with `rng.permutation(len(X))`, taking 20% for test (`n_test = int(0.2 * len(X))`).
2. Use `np.argsort(probs_0)[::-1][:2]` to grab the highest and second-highest predicted digit indices.
3. Tune `lr=0.15` with `batch_size=64` across `80` epochs (~0.3s total runtime).

**Shortcut Functions Explained (New in This Problem):**
- **`np.argsort(a)`**
  - **What it does:** Returns the *indices* that would sort an array in ascending order; slicing `[::-1][:k]` gives the top-`k` indices.
  - **Arguments:** `a` (array_like), `axis=-1`.
  - **Returns (Type & Shape):** `int64` `numpy.ndarray` of indices matching `a`'s shape.
  - **Small Example:**
    ```python
    import numpy as np
    probs = np.array([0.05, 0.72, 0.03, 0.20])
    top2 = np.argsort(probs)[::-1][:2]
    print(top2.dtype, top2.tolist(), np.round(probs[top2], 2).tolist())
    ```
    **Output:**
    ```text
    int64 [1, 3] [0.72, 0.2]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    probs_l = [0.05, 0.72, 0.03, 0.20]
    top2_man = [idx for idx, _ in sorted(enumerate(probs_l), key=lambda kv: kv[1], reverse=True)[:2]]
    print(top2_man, [probs_l[i] for i in top2_man])
    ```

**Solution:**
```python
# Reuses from earlier problems: softmax_cross_entropy (Problem 13), create_mini_batches (Problem 17), DenseLayer, SequentialMLP (Problem 18), confusion_and_f1 (Problem 21)
import numpy as np
from sklearn.datasets import load_digits

def train_digits_mlp(
    epochs: int = 80, batch_size: int = 64, lr: float = 0.15, seed: int = 42
) -> tuple[float, float, list[tuple[int, float, float]], dict]:
    digits = load_digits()
    X = digits.data.astype(np.float64) / 16.0
    y = digits.target.astype(int)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(0.2 * len(X))
    X_te, X_tr = X[idx[:n_test]], X[idx[n_test:]]
    y_te, y_tr = y[idx[:n_test]], y[idx[n_test:]]

    model = SequentialMLP([
        DenseLayer(64, 64, activation="relu", seed=seed + 1),
        DenseLayer(64, 32, activation="relu", seed=seed + 2),
        DenseLayer(32, 10, activation="linear", seed=seed + 3),
    ])

    history = []
    for ep in range(epochs):
        for xb, yb in create_mini_batches(X_tr, y_tr, batch_size=batch_size, seed=seed + ep):
            logits = model.forward(xb)
            _, _, dlogits, _ = softmax_cross_entropy(logits, yb)
            model.backward(dlogits)
            model.step(lr=lr)

        if ep % 20 == 0 or ep == epochs - 1:
            _, tr_loss, _, _ = softmax_cross_entropy(model.forward(X_tr), y_tr)
            _, _, _, te_preds = softmax_cross_entropy(model.forward(X_te), y_te)
            te_acc = float(np.mean(te_preds == y_te))
            history.append((ep, round(tr_loss, 4), round(te_acc, 4)))

    te_probs, _, _, final_preds = softmax_cross_entropy(model.forward(X_te), y_te)
    test_acc = float(np.mean(final_preds == y_te))
    _, _, _, macro_f1 = confusion_and_f1(y_te, final_preds, n_classes=10)

    top2_idx = np.argsort(te_probs[0])[::-1][:2]
    top2_sample = {
        "true_digit": int(y_te[0]),
        "top2_digits": top2_idx.tolist(),
        "top2_probs": [round(float(te_probs[0, i]), 4) for i in top2_idx],
    }
    return round(test_acc, 4), macro_f1, history, top2_sample
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1 (80-epoch Digits MLP):
test_acc = 0.9694 (96.94%), macro_f1 = 0.9693
history (epoch, train_loss, test_acc) = [(0, 1.5304, 0.6184), (20, 0.1139, 0.9443), (40, 0.0296, 0.9694), (60, 0.0201, 0.9805), (79, 0.009, 0.9694)]

Example 2 (Sample #0 top-2 prediction):
top2_sample = {'true_digit': 2, 'top2_digits': [2, 3], 'top2_probs': [0.9991, 0.0005]}
```

![Figure 2 (Problem 23): Handwritten Digits 64->64->32->10 training progress and 359-image test confusion matrix (96.94% accuracy).](assets/wb_digits_results.png)

**Explanation of the Output:** On 1,797 `8x8` digit images (1,438 train / 359 test), train loss drops smoothly from `1.5304` (epoch 0) to `0.0090` (epoch 79), climbing from `61.84%` to `96.94%` unseen test accuracy (`macro_f1 = 0.9693`) using zero PyTorch or TensorFlow. For test image #0 (true digit `2`), the network assigns `99.91%` confidence to `2` (`0.05%` to `3`).

---

## Level 6: Advanced Techniques

*Implement modern deep learning building blocks from scratch in NumPy: Xavier & He initialization, Momentum & Adam optimizers, Inverted Dropout, exact 1D Batch Normalization (forward + backward), 2D Convolution (`conv2d`), L2 regularization, and Residual skip connections.*

### Problem 24: Xavier / Glorot & He Weight Initialization
**Difficulty:** Medium | **Level:** Level 6: Advanced Techniques

**Concept Note:** If weights in a 6-layer network start too small (`0.01`) or too large (`1.0`), activations shrink toward `0` (vanishing signal) or explode toward infinity before training even begins! Xavier init scales variance to `1 / fan_in` (great for `tanh`/`sigmoid`), while He init scales to `2 / fan_in` to compensate for ReLU zeroing out half of all activations.

**Problem Statement:** Write `init_weights(fan_in, fan_out, mode, seed=42)` supporting `'naive'` (`std=0.01`), `'xavier'` (`sqrt(1/fan_in)`), and `'he'` (`sqrt(2/fan_in)`), and `measure_layer_stds(mode, depth=6, width=128, seed=42)` that passes a `(256, width)` unit-Gaussian batch through `depth` ReLU layers and returns `[std_layer_1, ..., std_layer_depth]`.

**Function Signature:**
```python
def init_weights(fan_in: int, fan_out: int, mode: str, seed: int = 42) -> np.ndarray:
def measure_layer_stds(mode: str, depth: int = 6, width: int = 128, seed: int = 42) -> list[float]:
```

**Constraints:**
- `mode` in `{'naive', 'xavier', 'he'}`.
- Use `rng.standard_normal((fan_in, fan_out))` multiplied by the scale factor.
- Verify `'he'` keeps final layer std in `[0.5, 1.5]` while `'naive'` collapses `< 1e-6`.

**Examples:**
> **Example 1**
> - **Input:** `init_weights(128, 64, 'he', seed=42)` weight matrix empirical std vs theoretical `sqrt(2/128)`
> - **Expected Output:**
> ```text
> W_he shape=(128, 64), theoretical std=0.1250, empirical std=0.1254
> ```

> **Example 2**
> - **Input:** 6-layer ReLU activation std comparison across `'naive'`, `'xavier'`, and `'he'`
> - **Expected Output:**
> ```text
> naive : ['6.51e-02', '5.25e-03', '4.17e-04', '3.33e-05', '2.54e-06', '2.10e-07']
> xavier: [0.5758, 0.4101, 0.2877, 0.2031, 0.137, 0.1002]
> he    : [0.8143, 0.8202, 0.8137, 0.8124, 0.7752, 0.8018]
> ```

**Hints:**
1. For `'he'`, `scale = np.sqrt(2.0 / fan_in)`; for `'xavier'`, `scale = np.sqrt(1.0 / fan_in)`.
2. Track layer output standard deviations with `float(np.sqrt(np.var(h)))` or `float(np.std(h))`.
3. Pass `rng` seed `seed + layer_idx` so each layer gets independent weights.

**Shortcut Functions Explained (New in This Problem):**
- **`np.sqrt(x)`**
  - **What it does:** Computes elementwise square root `√x` for scalars or arrays.
  - **Arguments:** `x` (non-negative scalar or `array_like`).
  - **Returns (Type & Shape):** `np.float64` scalar (shape `()`) for scalar input, or `ndarray` matching `x.shape`.
  - **Small Example:**
    ```python
    import numpy as np
    s = np.sqrt(2.0 / 128)
    print(type(s).__name__, round(float(s), 6))
    ```
    **Output:**
    ```text
    float64 0.125
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    import math
    s_man = math.sqrt(2.0 / 128)
    print(round(s_man, 6))
    ```
- **`rng.standard_normal(size)`**
  - **What it does:** Samples independent standard normal `N(0, 1)` floats directly (`loc=0, scale=1` fast path).
  - **Arguments:** `size` (`int` or tuple of `int`s).
  - **Returns (Type & Shape):** `float64` `numpy.ndarray` of shape `size`.
  - **Small Example:**
    ```python
    import numpy as np
    rng = np.random.default_rng(42)
    Z = rng.standard_normal((2, 3))
    print(Z.shape, np.round(Z, 4).tolist())
    ```
    **Output:**
    ```text
    (2, 3) [[0.3047, -1.04, 0.7505], [0.9406, -1.951, -1.3022]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    import random
    r = random.Random(42)
    Z_man = [[round(r.gauss(0.0, 1.0), 4) for _ in range(3)] for _ in range(2)]
    print((2, 3), Z_man)
    ```
- **`np.var(a)`**
  - **What it does:** Computes the variance `(1/N) ∑ (xᵢ - μ)²` of array elements.
  - **Arguments:** `a` (array_like), optional `axis`, `keepdims`, `ddof=0`.
  - **Returns (Type & Shape):** `np.float64` scalar (or `ndarray` if `axis` specified).
  - **Small Example:**
    ```python
    import numpy as np
    x = np.array([1.0, 3.0, 5.0])
    v = np.var(x)
    print(type(v).__name__, round(float(v), 6))
    ```
    **Output:**
    ```text
    float64 2.666667
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    x_l = [1.0, 3.0, 5.0]
    mu = sum(x_l) / len(x_l)
    v_man = sum((a - mu) ** 2 for a in x_l) / len(x_l)
    print(round(v_man, 6))
    ```

**Solution:**
```python
import numpy as np

def init_weights(fan_in: int, fan_out: int, mode: str, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if mode == "naive":
        scale = 0.01
    elif mode == "xavier":
        scale = float(np.sqrt(1.0 / fan_in))
    elif mode == "he":
        scale = float(np.sqrt(2.0 / fan_in))
    else:
        raise ValueError(f"Unknown init mode: {mode}")
    return rng.standard_normal((fan_in, fan_out)) * scale

def measure_layer_stds(mode: str, depth: int = 6, width: int = 128, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    h = rng.standard_normal((256, width))
    stds = []
    for layer_idx in range(depth):
        W = init_weights(width, width, mode=mode, seed=seed + layer_idx + 1)
        h = np.maximum(0.0, h @ W)
        stds.append(float(np.sqrt(np.var(h))))
    return stds
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1:
W_he shape=(128, 64), theoretical std=0.1250, empirical std=0.1254

Example 2 (6-layer ReLU activation stds):
naive : ['6.51e-02', '5.25e-03', '4.17e-04', '3.33e-05', '2.54e-06', '2.10e-07']
xavier: [0.5758, 0.4101, 0.2877, 0.2031, 0.137, 0.1002]
he    : [0.8143, 0.8202, 0.8137, 0.8124, 0.7752, 0.8018]
```

**Explanation of the Output:** In Example 1, `init_weights(128, 64, 'he')` matches `sqrt(2/128) = 0.1250` with empirical weight std `0.1254`. In Example 2, passing unit-Gaussian data through 6 ReLU layers causes `'naive'` (`0.01`) activations to collapse from `6.51e-02` to `2.10e-07`, and `'xavier'` to shrink from `0.5758` to `0.1002`, while `'he'` preserves healthy activation scale (`0.8143 -> 0.8018`) all the way to layer 6.

---

### Problem 25: Momentum & Adam Optimizers from Scratch
**Difficulty:** Hard | **Level:** Level 6: Advanced Techniques

**Concept Note:** Plain SGD oscillates wildly across steep narrow valleys while crawling along flat directions. Momentum tracks an exponentially smoothed gradient velocity (`v`), while Adam tracks BOTH the 1st moment (`m`, direction) and 2nd uncentered moment (`v`, gradient scale) with bias correction (`1 - beta^t`) to adapt per-parameter step sizes.

**Problem Statement:** Implement `AdamOptimizer(lr=0.1, beta1=0.9, beta2=0.999, eps=1e-8)` with `.step(params, grads)` supporting a list of parameter arrays, and `compare_optimizers(steps=100)` minimizing the steep valley `f(x, y) = 0.5*(x^2 + 50*y^2)` starting from `[4.0, 2.0]` with Vanilla SGD (`lr=0.03`), Momentum (`lr=0.03, beta=0.9`), and Adam (`lr=0.2`).

**Function Signature:**
```python
class AdamOptimizer:
    def step(self, params: list[np.ndarray], grads: list[np.ndarray]) -> None: ...
def compare_optimizers(steps: int = 100) -> dict[str, dict]:
```

**Constraints:**
- `params` and `grads` are lists of matching-shape `float64` NumPy arrays updated in-place.
- Increment `self.t += 1` once per `.step()` call and apply bias correction `m / (1 - beta1**t)` and `v / (1 - beta2**t)`.
- Show Adam reaches loss `< 0.005` cleanly in 100 steps and beats both SGD and Momentum.

**Examples:**
> **Example 1**
> - **Input:** Single `AdamOptimizer(lr=0.1).step` on `[np.array([2.0, -3.0])]` with gradient `[2.0, -150.0]`
> - **Expected Output:**
> ```text
> updated xy = [1.9, -2.9]
> ```

> **Example 2**
> - **Input:** `compare_optimizers(steps=100)` minimizing `0.5 * (x^2 + 50 * y^2)` from `[4.0, 2.0]`
> - **Expected Output:**
> ```text
> sgd      -> final_loss=0.019226, final_xy=[0.1902, 0.0]
>   momentum -> final_loss=0.004719, final_xy=[-0.0099, -0.0022]
>   adam     -> final_loss=0.000657, final_xy=[-0.0168, 0.0059]
> ```

**Hints:**
1. Lazily initialize `self.m = [np.zeros_like(p) for p in params]` and `self.v = [np.zeros_like(p) for p in params]` on the first `.step()`.
2. Loop with `for i, (p, g) in enumerate(zip(params, grads)):` combining `enumerate` and `zip`!
3. Valley gradient for `f(x, y) = 0.5*(x^2 + 50*y^2)` is simply `[x, 50*y]`.

**Shortcut Functions Explained (New in This Problem):**
- **`enumerate(zip(params, grads))`**
  - **What it does:** Pairs every parameter with its gradient AND yields its slot index `i` so optimizer state buffers `m[i], v[i]` update cleanly.
  - **Arguments:** `zip(params, grads)` wrapped inside `enumerate(...)`.
  - **Returns (Type & Shape):** Iterator yielding `(index, (param_i, grad_i))`.
  - **Small Example:**
    ```python
    import numpy as np
    p_list = [np.array([2.0]), np.array([4.0])]
    g_list = [np.array([0.5]), np.array([1.0])]
    m_buf = [np.zeros_like(p) for p in p_list]
    for i, (p, g) in enumerate(zip(p_list, g_list)):
        m_buf[i] = 0.9 * m_buf[i] + 0.1 * g
        p -= m_buf[i]
    print([p.tolist() for p in p_list])
    ```
    **Output:**
    ```text
    [[1.95], [3.9]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    p_m = [2.0, 4.0]; g_m = [0.5, 1.0]; m_m = [0.0, 0.0]
    i = 0
    while i < len(p_m):
        m_m[i] = 0.9 * m_m[i] + 0.1 * g_m[i]
        p_m[i] -= m_m[i]
        i += 1
    print([[v] for v in p_m])
    ```

**Solution:**
```python
import numpy as np

class AdamOptimizer:
    def __init__(self, lr: float = 0.1, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m: list[np.ndarray] = []
        self.v: list[np.ndarray] = []

    def step(self, params: list[np.ndarray], grads: list[np.ndarray]) -> None:
        if not self.m:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * np.square(g)
            m_hat = self.m[i] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1.0 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def compare_optimizers(steps: int = 100) -> dict[str, dict]:
    def valley_loss_grad(xy: np.ndarray) -> tuple[float, np.ndarray]:
        x, y = xy[0], xy[1]
        loss = 0.5 * (x * x + 50.0 * y * y)
        grad = np.array([x, 50.0 * y], dtype=np.float64)
        return float(loss), grad

    # 1. Vanilla SGD
    p_sgd = np.array([4.0, 2.0])
    sgd_losses = []
    for _ in range(steps):
        l, g = valley_loss_grad(p_sgd)
        sgd_losses.append(l)
        p_sgd -= 0.03 * g

    # 2. Momentum
    p_mom = np.array([4.0, 2.0])
    vel = np.zeros_like(p_mom)
    mom_losses = []
    for _ in range(steps):
        l, g = valley_loss_grad(p_mom)
        mom_losses.append(l)
        vel = 0.9 * vel + g
        p_mom -= 0.03 * vel

    # 3. Adam
    p_adam = np.array([4.0, 2.0])
    opt = AdamOptimizer(lr=0.2)
    adam_losses = []
    for _ in range(steps):
        l, g = valley_loss_grad(p_adam)
        adam_losses.append(l)
        opt.step([p_adam], [g])

    return {
        "sgd": {"final_loss": round(sgd_losses[-1], 6), "final_xy": np.round(p_sgd, 4).tolist()},
        "momentum": {"final_loss": round(mom_losses[-1], 6), "final_xy": np.round(p_mom, 4).tolist()},
        "adam": {"final_loss": round(adam_losses[-1], 6), "final_xy": np.round(p_adam, 4).tolist()},
    }
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1 (1st Adam step):
updated xy = [1.9, -2.9]

Example 2 (100-step valley optimization):
  sgd      -> final_loss=0.019226, final_xy=[0.1902, 0.0]
  momentum -> final_loss=0.004719, final_xy=[-0.0099, -0.0022]
  adam     -> final_loss=0.000657, final_xy=[-0.0168, 0.0059]
```

![Figure 3 (Problem 25): Optimization trajectories and log-scale loss curves comparing SGD, Momentum, and Adam.](assets/wb_optimizers_compare.png)

**Explanation of the Output:** In Example 1, despite gradient `[2.0, -150.0]` differing by `75x` across axes, Adam's per-coordinate scaling `m_hat / sqrt(v_hat)` moves both parameters cleanly by `0.1` on step 1 (`[1.9, -2.9]`). In Example 2 over 100 steps, Adam reaches `final_loss = 0.000657` (`[-0.0168, 0.0059]`), outperforming Momentum (`0.004719`) and Vanilla SGD (`0.019226`, stuck at `x=0.1902`).

---

### Problem 26: Inverted Dropout (Train vs. Eval Mode)
**Difficulty:** Medium | **Level:** Level 6: Advanced Techniques

**Concept Note:** Dropout prevents hidden neurons from over-relying on specific neighbors by zeroing each activation with probability `p` during training. To keep expected activation sums identical at test time (when nothing is dropped), *inverted dropout* divides surviving activations by `(1 - p)` during training so `eval` mode needs zero scaling!

**Problem Statement:** Implement `DropoutLayer(p=0.5, seed=42)` with `forward(x, training=True)` and `backward(dout)`. When `training=True`, drop each element independently with probability `p` and scale survivors by `1 / (1 - p)`. When `training=False`, return `x` unchanged and pass `dout` unchanged in `backward`.

**Function Signature:**
```python
class DropoutLayer:
    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
    def backward(self, dout: np.ndarray) -> np.ndarray:
```

**Constraints:**
- `0.0 <= p < 1.0`.
- Store `self.mask` on `forward` so `backward` zeroes and scales the exact same positions.
- In `training=False`, output equals input identically (`x`).

**Examples:**
> **Example 1**
> - **Input:** `x = np.ones((2, 5))` with `DropoutLayer(p=0.4, seed=42)` in `training=True` and `backward(np.ones((2, 5)))`
> - **Expected Output:**
> ```text
> out_tr = [[1.6667, 1.6667, 1.6667, 1.6667, 0.0], [1.6667, 1.6667, 1.6667, 0.0, 1.6667]]
> ```

> **Example 2**
> - **Input:** Same input in `training=False` plus large-array mean check (`x = np.ones((1000, 100))`)
> - **Expected Output:**
> ```text
> eval == input: True large train mean = 1.0038
> ```

**Hints:**
1. Generate keep mask via `(self.rng.random(x.shape) >= self.p).astype(np.float64) / (1.0 - self.p)`.
2. If `p == 0.0` or `not training`, set `self.mask = np.ones_like(x)`.
3. `backward(dout)` simply returns `dout * self.mask`.

**Shortcut Functions Explained (New in This Problem):**
- **`rng.random(size)`**
  - **What it does:** Samples independent uniform floats in `[0.0, 1.0)` matching shape `size`.
  - **Arguments:** `size` (`int` or shape tuple).
  - **Returns (Type & Shape):** `float64` `numpy.ndarray` of shape `size`.
  - **Small Example:**
    ```python
    import numpy as np
    rng = np.random.default_rng(42)
    u = rng.random((2, 4))
    mask = (u >= 0.5).astype(float)
    print(u.shape, mask.tolist())
    ```
    **Output:**
    ```text
    (2, 4) [[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    import random
    r = random.Random(42)
    u_man = [[r.random() for _ in range(4)] for _ in range(2)]
    mask_man = [[1.0 if val >= 0.5 else 0.0 for val in row] for row in u_man]
    print((2, 4), mask_man)
    ```
- **`np.ones_like(a)`**
  - **What it does:** Creates an all-ones array with the exact same shape and dtype as `a` (twin of `np.zeros_like`).
  - **Arguments:** `a` (reference `ndarray`).
  - **Returns (Type & Shape):** `numpy.ndarray` of `1.0`s matching `a.shape` and `a.dtype`.
  - **Small Example:**
    ```python
    import numpy as np
    x = np.array([[2.0, 3.0], [4.0, 5.0]])
    ones = np.ones_like(x)
    print(ones.shape, ones.tolist())
    ```
    **Output:**
    ```text
    (2, 2) [[1.0, 1.0], [1.0, 1.0]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    x_l = [[2.0, 3.0], [4.0, 5.0]]
    ones_man = [[1.0 for _ in row] for row in x_l]
    print((len(ones_man), len(ones_man[0])), ones_man)
    ```

**Solution:**
```python
import numpy as np

class DropoutLayer:
    def __init__(self, p: float = 0.5, seed: int = 42):
        if not (0.0 <= p < 1.0):
            raise ValueError("Drop probability p must be in [0.0, 1.0)")
        self.p = float(p)
        self.rng = np.random.default_rng(seed)
        self.mask: np.ndarray | None = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if not training or self.p == 0.0:
            self.mask = np.ones_like(x_arr)
            return x_arr.copy()
        keep_prob = 1.0 - self.p
        self.mask = (self.rng.random(x_arr.shape) >= self.p).astype(np.float64) / keep_prob
        return x_arr * self.mask

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return np.asarray(dout, dtype=np.float64) * self.mask
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1 (Train mode, p=0.4 -> survivors scaled by 1/0.6 = 1.6667):
out_tr = [[1.6667, 1.6667, 1.6667, 1.6667, 0.0], [1.6667, 1.6667, 1.6667, 0.0, 1.6667]]

Example 2 (Eval mode & large-batch mean invariance):
eval == input: True large train mean = 1.0038
```

**Explanation of the Output:** In Example 1 (`p=0.4`), kept entries equal `1 / 0.6 = 1.6667` while dropped slots equal `0.0` (2 dropped out of 10). In Example 2, `training=False` returns the exact untouched input (`True`), and across a `1000 x 100` tensor at `p=0.5`, inverted scaling keeps the batch mean at `1.0038` (~`1.0`), ensuring test-time activations stay calibrated.

---

### Problem 27: Batch Normalization (1D Forward & Exact Backward Pass)
**Difficulty:** Hard | **Level:** Level 6: Advanced Techniques

**Concept Note:** As early weights update, the distribution feeding later layers shifts constantly (internal covariate shift). BatchNorm normalizes each feature across the mini-batch to mean `0` and variance `1`, scales/shifts by learnable `gamma` and `beta`, and tracks `running_mean`/`running_var` via exponential moving average for test time.

**Problem Statement:** Implement `BatchNorm1D(num_features, momentum=0.9, eps=1e-5)` with `forward(x, training=True)` and exact analytical `backward(dout)` returning `(dx, dgamma, dbeta)`, verified against numerical gradients (`Problem 14`).

**Function Signature:**
```python
class BatchNorm1D:
    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
    def backward(self, dout: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
```

**Constraints:**
- `x` has shape `(B, D)` with `B >= 2` during training.
- Update `running_mean = momentum * running_mean + (1 - momentum) * batch_mean` (and same for `running_var`).
- `backward(dout)` must match central finite differences (`rel_error < 1e-7`).

**Examples:**
> **Example 1**
> - **Input:** `X = np.array([[1.0, 100.0], [3.0, 200.0], [5.0, 300.0]])` through `BatchNorm1D(2)` (train & eval)
> - **Expected Output:**
> ```text
> out mean = [0.0, 0.0] out std = [1.0, 1.0]
> out = [[-1.2247, -1.2247], [0.0, 0.0], [1.2247, 1.2247]]
> running_mean = [[0.3, 20.0]]
> ```

> **Example 2**
> - **Input:** Finite-difference `gradient_check` on `dx` with upstream gradient `dout`
> - **Expected Output:**
> ```text
> dx = [[-0.244948, -0.000612], [0.489897, 0.001225], [-0.244949, -0.000612]]
> rel_error = 1.91e-11
> ```

**Hints:**
1. Store `x_hat`, `inv_std = 1.0 / np.sqrt(var + eps)`, and `x_centered = x - mean` during `forward(..., training=True)`.
2. `dbeta = np.sum(dout, axis=0, keepdims=True)` and `dgamma = np.sum(dout * x_hat, axis=0, keepdims=True)`.
3. Simplified exact BatchNorm input gradient: `dx_hat = dout * gamma`; `dx = (1/B) * inv_std * (B * dx_hat - sum(dx_hat, 0) - x_hat * sum(dx_hat * x_hat, 0))`!

**Shortcut Functions Explained (New in This Problem):**
- **`np.var(a, axis=0, keepdims=True)`**
  - **What it does:** Computes column-wise variance across the batch (`axis=0`) while preserving `(1, D)` shape for broadcasting.
  - **Arguments:** `a` (`ndarray` `(B, D)`), `axis=0`, `keepdims=True`.
  - **Returns (Type & Shape):** `float64` `numpy.ndarray` of shape `(1, D)`.
  - **Small Example:**
    ```python
    import numpy as np
    X = np.array([[1.0, 10.0], [3.0, 30.0]])
    v = np.var(X, axis=0, keepdims=True)
    print(v.shape, v.tolist())
    ```
    **Output:**
    ```text
    (1, 2) [[1.0, 100.0]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    X_l = [[1.0, 10.0], [3.0, 30.0]]
    B, D = 2, 2
    v_man = [[sum((X_l[r][c] - sum(X_l[k][c] for k in range(B)) / B) ** 2 for r in range(B)) / B for c in range(D)]]
    print((1, D), v_man)
    ```

**Solution:**
```python
# Reuses from earlier problems: gradient_check (Problem 14)
import numpy as np

class BatchNorm1D:
    def __init__(self, num_features: int, momentum: float = 0.9, eps: float = 1e-5):
        self.gamma = np.ones((1, num_features), dtype=np.float64)
        self.beta = np.zeros((1, num_features), dtype=np.float64)
        self.momentum = momentum
        self.eps = eps
        self.running_mean = np.zeros((1, num_features), dtype=np.float64)
        self.running_var = np.ones((1, num_features), dtype=np.float64)
        self.cache: tuple | None = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if training:
            mu = np.mean(x_arr, axis=0, keepdims=True)
            var = np.var(x_arr, axis=0, keepdims=True)
            inv_std = 1.0 / np.sqrt(var + self.eps)
            x_centered = x_arr - mu
            x_hat = x_centered * inv_std
            out = self.gamma * x_hat + self.beta
            self.running_mean = self.momentum * self.running_mean + (1.0 - self.momentum) * mu
            self.running_var = self.momentum * self.running_var + (1.0 - self.momentum) * var
            self.cache = (x_hat, inv_std, x_arr.shape[0])
            return out
        x_hat = (x_arr - self.running_mean) / np.sqrt(self.running_var + self.eps)
        return self.gamma * x_hat + self.beta

    def backward(self, dout: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_hat, inv_std, B = self.cache
        dout_arr = np.asarray(dout, dtype=np.float64)
        dbeta = np.sum(dout_arr, axis=0, keepdims=True)
        dgamma = np.sum(dout_arr * x_hat, axis=0, keepdims=True)
        dx_hat = dout_arr * self.gamma
        dx = (1.0 / B) * inv_std * (
            B * dx_hat
            - np.sum(dx_hat, axis=0, keepdims=True)
            - x_hat * np.sum(dx_hat * x_hat, axis=0, keepdims=True)
        )
        return dx, dgamma, dbeta
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1 (Train forward):
out mean = [0.0, 0.0] out std = [1.0, 1.0]
out = [[-1.2247, -1.2247], [0.0, 0.0], [1.2247, 1.2247]]
running_mean = [[0.3, 20.0]]

Example 2 (Analytical vs Numerical Gradient Check):
dx = [[-0.244948, -0.000612], [0.489897, 0.001225], [-0.244949, -0.000612]]
rel_error = 1.91e-11
```

**Explanation of the Output:** In Example 1, `BatchNorm1D` centers `[[1, 100], [3, 200], [5, 300]]` so both columns share exact mean `[0.0, 0.0]`, std `[1.0, 1.0]`, and values `[[-1.2247, -1.2247], [0, 0], [1.2247, 1.2247]]`, while `running_mean` nudges toward the batch mean (`[[0.3, 20.0]]`). In Example 2, analytical `dx` matches central finite differences with relative error `1.91e-11` (`<< 1e-8`).

---

### Problem 28: 2D Convolution (conv2d), L2 Penalty & Residual Skip Block
**Difficulty:** Hard | **Level:** Level 6: Advanced Techniques

**Concept Note:** Images have spatial grids `(B, H, W, C_in)`: a 2D convolution pads borders with `np.pad` and slides small `(kH, kW, C_in)` filters across height and width to detect local edges/patterns. In very deep networks, Residual blocks compute `ReLU(F(x) + x)` so gradients flow straight back along the `+ x` skip highway, while L2 regularization adds `0.5 * lambda * sum(W^2)` to discourage oversized weights.

**Problem Statement:** Implement `conv2d_forward(X, W, b, padding=1, stride=1)` for NHWC tensor `X (B, H, W_img, C_in)` and kernel `W (kH, kW, C_in, C_out)`, plus `residual_block_forward(x, W1, b1, W2, b2, l2_lambda=1e-3)` returning `(out_res, l2_loss)` where `out_res = ReLU(ReLU(x @ W1 + b1) @ W2 + b2 + x)`.

**Function Signature:**
```python
def conv2d_forward(X: np.ndarray, W: np.ndarray, b: np.ndarray, padding: int = 1, stride: int = 1) -> np.ndarray:
def residual_block_forward(x: np.ndarray, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray, l2_lambda: float = 1e-3) -> tuple[np.ndarray, float]:
```

**Constraints:**
- `X.shape == (B, H, W_img, C_in)`, `W.shape == (kH, kW, C_in, C_out)`, `b.shape == (C_out,)`.
- Output spatial dims: `H_out = (H + 2 * padding - kH) // stride + 1`, `W_out = (W_img + 2 * padding - kW) // stride + 1`.
- Use `np.pad` strictly on spatial axes `1` and `2` (`((0,0), (padding,padding), (padding,padding), (0,0))`).

**Examples:**
> **Example 1**
> - **Input:** Vertical edge filter `3x3` (`[[-1,0,1]]` repeated) on a `1x4x4x1` half-dark/half-bright image (`padding=1, stride=1`)
> - **Expected Output:**
> ```text
> conv_out shape = (1, 4, 4, 1)
> feature_map = [[0.0, 2.0, 2.0, -2.0], [0.0, 3.0, 3.0, -3.0], [0.0, 3.0, 3.0, -3.0], [0.0, 2.0, 2.0, -2.0]]
> ```

> **Example 2**
> - **Input:** `residual_block_forward` on `x = [[1.0, -0.5, 2.0]]` with small weights and `l2_lambda=0.01`
> - **Expected Output:**
> ```text
> out_res = [[1.025, 0.0, 2.225]] l2_loss = 0.0042
> ```

**Hints:**
1. Pad `X_pad = np.pad(X, ((0, 0), (padding, padding), (padding, padding), (0, 0)), mode='constant')`.
2. For output position `(i, j)` and filter `c`, extract `patch = X_pad[:, i*stride:i*stride+kH, j*stride:j*stride+kW, :]` `(B, kH, kW, C_in)` and compute `np.sum(patch * W[:, :, :, c], axis=(1, 2, 3)) + b[c]`!
3. In `residual_block_forward`, L2 penalty is `0.5 * l2_lambda * (np.sum(np.square(W1)) + np.sum(np.square(W2)))`.

**Shortcut Functions Explained (New in This Problem):**
- **`np.pad(array, pad_width, mode='constant')`**
  - **What it does:** Adds border padding around specific axes of a multi-dimensional tensor (zero-padding spatial `H, W` axes only).
  - **Arguments:** `array` (ndarray), `pad_width` (tuple of `(before, after)` per axis), `mode='constant'`, `constant_values=0`.
  - **Returns (Type & Shape):** `numpy.ndarray` with enlarged shape along padded axes.
  - **Small Example:**
    ```python
    import numpy as np
    img = np.ones((1, 2, 2, 1))
    padded = np.pad(img, ((0, 0), (1, 1), (1, 1), (0, 0)), mode='constant')
    print(img.shape, '->', padded.shape)
    print(padded[0, :, :, 0].tolist())
    ```
    **Output:**
    ```text
    (1, 2, 2, 1) -> (1, 4, 4, 1)
    [[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    img_m = [[1.0, 1.0], [1.0, 1.0]]
    pad_m = [[0.0]*4, [0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0], [0.0]*4]
    print((1, 4, 4, 1), pad_m)
    ```
- **`np.sum(a, axis=(1, 2, 3))`**
  - **What it does:** Reduces multiple axes simultaneously—collapsing `(B, kH, kW, C_in)` into `(B,)` in one vectorized step.
  - **Arguments:** `a` (4D ndarray), `axis` (tuple of ints `(1, 2, 3)`).
  - **Returns (Type & Shape):** 1D `numpy.ndarray` of shape `(B,)`.
  - **Small Example:**
    ```python
    import numpy as np
    patch = np.ones((2, 3, 3, 2))
    s = np.sum(patch, axis=(1, 2, 3))
    print(s.shape, s.tolist())
    ```
    **Output:**
    ```text
    (2,) [18.0, 18.0]
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    s_man = [float(3 * 3 * 2), float(3 * 3 * 2)]
    print((2,), s_man)
    ```

**Solution:**
```python
import numpy as np

def conv2d_forward(
    X: np.ndarray, W: np.ndarray, b: np.ndarray, padding: int = 1, stride: int = 1
) -> np.ndarray:
    X_arr = np.asarray(X, dtype=np.float64)
    W_arr = np.asarray(W, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    B, H, W_img, _ = X_arr.shape
    kH, kW, _, C_out = W_arr.shape

    H_out = (H + 2 * padding - kH) // stride + 1
    W_out = (W_img + 2 * padding - kW) // stride + 1
    X_pad = np.pad(X_arr, ((0, 0), (padding, padding), (padding, padding), (0, 0)), mode="constant")
    out = np.zeros((B, H_out, W_out, C_out), dtype=np.float64)

    for i in range(H_out):
        for j in range(W_out):
            h0, w0 = i * stride, j * stride
            patch = X_pad[:, h0 : h0 + kH, w0 : w0 + kW, :]
            for c in range(C_out):
                out[:, i, j, c] = np.sum(patch * W_arr[:, :, :, c], axis=(1, 2, 3)) + b_arr[c]
    return out


def residual_block_forward(
    x: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    l2_lambda: float = 1e-3,
) -> tuple[np.ndarray, float]:
    x_arr = np.asarray(x, dtype=np.float64)
    h1 = np.maximum(0.0, x_arr @ W1 + b1)
    fx = h1 @ W2 + b2
    out_res = np.maximum(0.0, fx + x_arr)
    l2_loss = 0.5 * l2_lambda * float(np.sum(np.square(W1)) + np.sum(np.square(W2)))
    return out_res, round(l2_loss, 6)
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
Example 1 (3x3 Vertical Edge Conv2D, same padding):
conv_out shape = (1, 4, 4, 1)
feature_map = [[0.0, 2.0, 2.0, -2.0], [0.0, 3.0, 3.0, -3.0], [0.0, 3.0, 3.0, -3.0], [0.0, 2.0, 2.0, -2.0]]

Example 2 (Residual Skip Block + L2):
out_res = [[1.025, 0.0, 2.225]] l2_loss = 0.0042
```

**Explanation of the Output:** In Example 1, sliding the `3x3` vertical edge filter across the left-dark (`0`) / right-bright (`1`) border activates column 1 (`+2/+3`) and column 2 (`+2/+3`), while the right border drops back to `0` (`-2/-3`), clearly highlighting the vertical transition. In Example 2, the skip connection `+ x` preserves the `1.0` and `2.0` signals directly (`[1.025, 0.0, 2.225]`) while L2 penalty scores `0.0042`.

---

## Appendix A: Complete Shortcut Function Quick-Reference

Every Python, NumPy, and pandas shortcut introduced in this workbook is indexed below for fast review:

| Problem | Shortcut | Returns (Type & Shape) | Purpose |
| :--- | :--- | :--- | :--- |
| #1 | `np.array(object, dtype=None, copy=True)` | `numpy.ndarray` with shape matching the nested dimensions (e.g. `(R, C)`). | Creates a dense, typed NumPy `ndarray` from a Python list or nested list. |
| #1 | `arr.copy()` | `numpy.ndarray` with identical shape and dtype to the slice. | Allocates a fresh independent copy of an array or slice so mutations do not leak back. |
| #2 | `np.reshape(a, newshape)` | `numpy.ndarray` with shape `newshape`. | Changes the shape tuple of an array without changing the order or total count of its elements. |
| #2 | `np.mean(a, axis=0, keepdims=True)` | `numpy.ndarray` of shape `(1, D)` when `a` has shape `(B, D)` and `axis=0, keepdims=True`. | Computes arithmetic mean along `axis=0` (down rows) while keeping the reduced axis as size `1`. |
| #2 | `arr.T / np.transpose(a)` | `numpy.ndarray` view with shape `(D, B)` for a `(B, D)` input. | Reverses the axes of an array, swapping rows and columns for 2D matrices. |
| #3 | `np.dot(a, b)` | NumPy scalar (`np.float64` / `np.int64`, shape `()`) for 1D inputs; `ndarray` `(B, H)` for 2D inputs. | Computes the inner (dot) product of two 1D vectors, or matrix multiplication for 2D arrays. |
| #3 | `@ operator (np.matmul(a, b))` | `numpy.ndarray` of shape `(B, H)`. | Performs matrix multiplication across 2D matrices or batches of matrices `(..., B, D) @ (..., D, H)`. |
| #4 | `np.clip(a, a_min, a_max)` | `numpy.ndarray` with the same shape as `a`. | Limits every value in `a` to stay within `[a_min, a_max]`. |
| #4 | `np.maximum(x1, x2)` | `numpy.ndarray` of broadcasted shape (here same shape as `x2`). | Takes elementwise maximum of two arrays (or an array and a broadcast scalar). |
| #4 | `np.where(condition, x, y)` | `numpy.ndarray` matching the broadcasted shape of `condition`, `x`, and `y`. | Vectorized ternary expression: returns element from `x` where `condition` is `True`, else from `y`. |
| #4 | `np.sum(a, axis=None)` | NumPy scalar (shape `()`) if `axis=None`, or `ndarray` with reduced axis. | Sums all elements of `a` (when `axis=None`) or along a chosen axis. |
| #5 | `np.asarray(a, dtype=None)` | `numpy.ndarray` matching `a`'s shape. | Converts input to an `ndarray`, avoiding an extra memory copy if `a` is already an `ndarray` of the same dtype. |
| #5 | `np.exp(x)` | `numpy.ndarray` (or NumPy scalar for 0D) with identical shape to `x`. | Computes `e^x` elementwise across scalars or arrays of any shape. |
| #6 | `np.tanh(x)` | `numpy.ndarray` of identical shape to `x`. | Computes hyperbolic tangent `(e^x - e^(-x)) / (e^x + e^(-x))` smoothly mapping values into `(-1.0, 1.0)`. |
| #7 | `np.square(x)` | `numpy.ndarray` of identical shape to `x`. | Computes elementwise `x²` cleanly on arrays without modifying the input. |
| #7 | `np.log(x)` | `numpy.ndarray` of identical shape to `x`. | Computes elementwise natural logarithm `ln(x)` (base `e`). |
| #8 | `arr.reshape(-1, 1)` | `numpy.ndarray` of shape `(B, 1)`. | Forces a 1D `(B,)` or `(B, 1)` array into an explicit 2D column vector `(B, 1)`; `-1` auto-computes `B`. |
| #9 | `np.zeros(shape, dtype=float)` | `numpy.ndarray` of shape `shape` filled with zeros. | Creates an array filled with `0.0` of the requested shape and dtype. |
| #9 | `enumerate(iterable, start=0)` | `enumerate` iterator yielding `(int, element)` tuples. | Wraps any Python iterable to yield `(index, item)` pairs without maintaining a manual counter variable. |
| #9 | `arr.astype(dtype)` | `numpy.ndarray` with the same shape as `arr` and new `dtype`. | Returns a copy of `arr` cast to a specified data type (e.g. turning `bool` predictions into `0`/`1` `int`). |
| #9 | `arr.ravel()` | 1D `numpy.ndarray` of shape `(arr.size,)`. | Flattens a multi-dimensional array into a 1D array `(N,)` without copying when possible. |
| #10 | `np.round(a, decimals=0)` | `numpy.ndarray` with the same shape as `a`. | Rounds every floating-point entry of `a` to the given number of decimal places. |
| #11 | `Boolean mask multiplication (Z > 0) * dA` | `bool` `ndarray` from `Z > 0`; multiplying by float `dA` yields `float64` `ndarray` of the same shape. | Uses elementwise comparison `Z > 0` to build a `bool` mask where `True` acts as `1.0` and `False` as `0.0` in arithmetic. |
| #12 | `np.sum(a, axis=0, keepdims=True)` | `numpy.ndarray` of shape `(1, H_out)`. | Sums rows down each column (`axis=0`) while preserving a `(1, H_out)` 2D bias shape instead of collapsing to `(H_out,)`. |
| #13 | `np.max(a, axis=1, keepdims=True)` | `numpy.ndarray` of shape `(B, 1)`. | Finds the maximum value across columns (`axis=1`) of each row while keeping shape `(B, 1)` for row-wise broadcasting. |
| #13 | `np.eye(N)[y]` | `numpy.ndarray` of shape `(B, C)` (`float64`) with `1.0` at each sample's true class. | Builds a `(N, N)` identity matrix and uses integer array indexing `[y]` to extract one-hot rows in one expression. |
| #13 | `np.argmax(a, axis=1)` | 1D `int64` `numpy.ndarray` of shape `(B,)`. | Returns the column index of the maximum element in every row. |
| #14 | `np.zeros_like(a)` | `numpy.ndarray` of zeros matching `a.shape` and `a.dtype`. | Creates an all-zero array with the exact same shape and dtype as `a`. |
| #14 | `np.linalg.norm(x)` | `np.float64` scalar (shape `()`) when `axis=None`. | Computes the Euclidean L2 vector norm `√(∑ xᵢ²)` (or Frobenius norm for matrices). |
| #15 | `np.random.default_rng(seed) & rng.normal(loc, scale, size)` | `rng`: `numpy.random.Generator`; `rng.normal(...)`: `numpy.ndarray` of shape `size`. | Creates an isolated modern random generator (`Generator`) and samples Gaussian weights without touching global NumPy RNG state. |
| #15 | `zip(*iterables)` | `zip` iterator yielding tuples `(item_from_1, item_from_2, ...)`. | Pairs corresponding items from multiple lists/tuples side-by-side (`(param_i, grad_i)`) so loops stay clean and index-free. |
| #16 | `rng.permutation(n)` | 1D `int64` `numpy.ndarray` of shape `(n,)`. | Returns a newly shuffled array containing integers `0 .. n-1` (or a shuffled copy of an array). |
| #16 | `np.std(a, axis=0, keepdims=True)` | `numpy.ndarray` of shape `(1, D)`. | Computes column-wise standard deviation while keeping shape `(1, D)` so `(X - mu) / sigma` broadcasts cleanly. |
| #17 | `range(start, stop, step)` | Lazy `range` sequence of integers. | Generates integer step offsets `start, start+step, ...` below `stop` cleanly in O(1) memory. |
| #17 | `List comprehension [(X[i:i+bs], y[i:i+bs]) for i in ...]` | Python `list` of length `ceil(N / batch_size)`. | Builds a list of `(X_batch, y_batch)` tuples directly in a single readable expression instead of `.append()` loops. |
| #18 | `reversed(sequence)` | Reverse iterator yielding items from last to first. | Returns a reverse iterator over any list/tuple in O(1) extra memory without copying the list like `seq[::-1]`. |
| #19 | `np.linspace(start, stop, num)` | 1D `float64` `numpy.ndarray` of shape `(num,)`. | Generates `num` evenly spaced floating-point values from `start` through `stop` (inclusive by default). |
| #19 | `np.column_stack(tup) & np.vstack(tup)` | 2D `numpy.ndarray` (`(N, K)` for `column_stack`, `(sum_rows, K)` for `vstack`). | `column_stack` pairs 1D `(N,)` coordinate vectors into `(N, 2)` columns; `vstack` stacks `(N, 2)` clouds vertically into `(2N, 2)`. |
| #19 | `np.concatenate(arrays, axis=0)` | `numpy.ndarray` with summed length along `axis`. | Joins multiple arrays end-to-end along an existing axis (here gluing `[0, 0, ...]` and `[1, 1, ...]` label vectors). |
| #20 | `pd.get_dummies(data, columns=..., dtype=np.float64)  [commonly called 'df.get_dummies']` | `pandas.DataFrame` of shape `(N, D_expanded)`. | One-hot encodes specified categorical columns of a DataFrame into `0.0/1.0` indicator columns. Note: it is a top-level `pandas` function `pd.get_dummies(df, ...)`, not a `df` method. |
| #20 | `df.drop(columns=...) & df.to_numpy(dtype=...)` | `drop`: `DataFrame`; `to_numpy`: `numpy.ndarray` of shape `(N, D)`. | `drop(columns=...)` removes target/unused columns cleanly without mutating `df`; `to_numpy()` converts the DataFrame into a raw NumPy array. |
| #21 | `np.bincount(x, minlength=0)` | 1D `int64` `numpy.ndarray` of length `>= minlength`. | Counts occurrences of each non-negative integer value `0..max` in a 1D integer array in C speed. |
| #21 | `np.diag(v)` | 1D `numpy.ndarray` of shape `(C,)`. | Extracts the main diagonal entries `[v[0,0], v[1,1], ...]` from a 2D square matrix. |
| #22 | `pd.cut(x, bins, labels=...)` | `pandas.Series` (Categorical dtype) of length `N`. | Buckets a continuous numeric Series into discrete categorical interval labels (ready for `pd.get_dummies`). |
| #22 | `np.unique(ar, return_counts=True)` | Tuple `(unique_values, counts)` of two 1D `ndarray`s. | Finds sorted unique class IDs in an array along with the sample count of each class. |
| #23 | `np.argsort(a)` | `int64` `numpy.ndarray` of indices matching `a`'s shape. | Returns the *indices* that would sort an array in ascending order; slicing `[::-1][:k]` gives the top-`k` indices. |
| #24 | `np.sqrt(x)` | `np.float64` scalar (shape `()`) for scalar input, or `ndarray` matching `x.shape`. | Computes elementwise square root `√x` for scalars or arrays. |
| #24 | `rng.standard_normal(size)` | `float64` `numpy.ndarray` of shape `size`. | Samples independent standard normal `N(0, 1)` floats directly (`loc=0, scale=1` fast path). |
| #24 | `np.var(a)` | `np.float64` scalar (or `ndarray` if `axis` specified). | Computes the variance `(1/N) ∑ (xᵢ - μ)²` of array elements. |
| #25 | `enumerate(zip(params, grads))` | Iterator yielding `(index, (param_i, grad_i))`. | Pairs every parameter with its gradient AND yields its slot index `i` so optimizer state buffers `m[i], v[i]` update cleanly. |
| #26 | `rng.random(size)` | `float64` `numpy.ndarray` of shape `size`. | Samples independent uniform floats in `[0.0, 1.0)` matching shape `size`. |
| #26 | `np.ones_like(a)` | `numpy.ndarray` of `1.0`s matching `a.shape` and `a.dtype`. | Creates an all-ones array with the exact same shape and dtype as `a` (twin of `np.zeros_like`). |
| #27 | `np.var(a, axis=0, keepdims=True)` | `float64` `numpy.ndarray` of shape `(1, D)`. | Computes column-wise variance across the batch (`axis=0`) while preserving `(1, D)` shape for broadcasting. |
| #28 | `np.pad(array, pad_width, mode='constant')` | `numpy.ndarray` with enlarged shape along padded axes. | Adds border padding around specific axes of a multi-dimensional tensor (zero-padding spatial `H, W` axes only). |
| #28 | `np.sum(a, axis=(1, 2, 3))` | 1D `numpy.ndarray` of shape `(B,)`. | Reduces multiple axes simultaneously—collapsing `(B, kH, kW, C_in)` into `(B,)` in one vectorized step. |

## Appendix B: Copy-Paste Template for Adding Your Own Problems (Problem 29+)

This workbook is designed as **one single living document**. To add a new problem (for example, Problem 29: Cosine Learning Rate Decay, Problem 30: Embedding Lookup Layer, or Problem 31: Multi-Head Self-Attention), copy the template below, paste it right above **Appendix A**, fill in real Python outputs, and re-export your PDF by running `python render_workbook_pdf.py` inside `d:\Machine_Learning`.

````markdown
### Problem 29: <Your Problem Title>
**Difficulty:** Easy | Medium | Hard | **Level:** Level 6: Advanced Techniques

**Concept Note:** <2-3 concise sentences explaining the core math/code idea.>

**Problem Statement:** <Exact inputs, processing steps, and return values.>

**Function Signature:**
```python
def your_function(x: np.ndarray) -> np.ndarray:
```

**Constraints:**
- <Shape, dtype, and numerical stability constraints>

**Examples:**
> **Example 1**
> - **Input:** `x = ...`
> - **Expected Output:**
> ```text
> <Paste exact real terminal output here>
> ```

**Hints:**
1. <Hint 1>

**Shortcut Functions Explained (New in This Problem):**
- **`np.your_shortcut(...)`**
  - **What it does:** ...
  - **Arguments:** ...
  - **Returns (Type & Shape):** ...
  - **Small Example:**
    ```python
    # minimal runnable snippet
    ```
    **Output:**
    ```text
    # exact real output
    ```
  - **Longer Manual Version It Replaces:**
    ```python
    # pure Python loop version
    ```

**Solution:**
```python
import numpy as np

def your_function(x: np.ndarray) -> np.ndarray:
    pass
```

**Verified Run Output (Real Python 3.13 Execution):**
```text
<Paste verified stdout>
```

**Explanation of the Output:** <Connect exact output values/shapes back to the code.>

---
````
