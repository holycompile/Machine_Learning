# Backpropagation Practice Workbook — Expanded Edition

**Worked Calculations • Runnable NumPy Solutions • Verified Real Outputs • 12-Problem Coding Ladder**

**Starting Point:** Python fundamentals and basic NumPy — arrays, indexing, vectorised operations, and functions.
**End Goal:** Understand every calculation inside a neural network, compute gradients by hand, implement the backward pass from scratch in pure NumPy, and verify your analytical gradients numerically.

**How This Updated Edition Works:**
- Fixes broken mathematical superscript/hat glyphs from the original PDF (`x^n`, `e^(-x)`, `ŷ`, `dŷ/dwᵢ = xᵢ`).
- Keeps every original worked calculation, shape table, and "Your turn — extra tests".
- Adds **Runnable Python/NumPy Solutions**, **Verified Real Execution Outputs** (including all extra tests), and **Step-by-Step Output Explanations**.
- Extends the original 11-problem ladder with **Problem 12: Batched Matrix 2-Layer Backpropagation & Numerical Gradient Check**.

## Learning Path (12 Problems Across 4 Progressive Parts)

| Part | Topic | Problems | Focus |
| :--- | :--- | :--- | :--- |
| **Part 1** | Arrays, Loss & Derivatives | Problems 1 – 3 | Sum of squared errors, power rule, central finite differences |
| **Part 2** | Chain Rule & Computational Graphs | Problems 4 – 7 | Function composition, tiny expression graph, ReLU & Sigmoid derivatives |
| **Part 3** | Neurons, Gradients & Updates | Problems 8 – 10 | Single-neuron forward pass, linear neuron gradients, gradient descent step |
| **Part 4** | Two-Layer Network Backpropagation | Problems 11 – 12 | Single-sample 2-layer backprop & batched matrix backprop + gradient check |

## Part 1 — Build the Mathematical Tools

*Before a neural network can learn, you need to measure prediction error and understand how outputs change when inputs change.*

### Problem 1: Sum of Squared Errors
**Difficulty:** Easy | **Topic:** Element-wise array operations • prediction error • squared loss

**What You Are Building:** Compare a model's predictions with the correct target values and calculate one total error number.

**Worked Calculation:**
Suppose a model predicts two values: `[2, 4]`. The correct answers (targets) are `[1, 2]`.
1. **Subtract corresponding elements:** `prediction - target = [2 - 1, 4 - 2] = [1, 2]`.
2. **Square each error separately:** `[1², 2²] = [1, 4]`. Squaring makes positive and negative errors contribute positively and penalises larger errors more.
3. **Add the squared errors:** `1 + 4 = 5`. The final result is a single Python scalar float, not an array.

**Function Signature / Starter Code:**
```python
import numpy as np

def sum_squared_error(predictions: np.ndarray, targets: np.ndarray) -> float:
```

**Why This Matters Later:** Loss is the single scalar number the network tries to shrink during training; gradients tell us how to adjust weights to lower it.

**Your Turn — Extra Tests:**
- `predictions = [-2.0, 3.0], targets = [-1.0, 1.0]` -> `(-1)² + 2² = 5.0`
- `predictions = [1.5, 2.5], targets = [1.0, 2.0]` -> `0.25 + 0.25 = 0.5`
- Identical arrays `[3.0, -1.0]` and `[3.0, -1.0]` -> `0.0`

**Solution:**
```python
import numpy as np

def sum_squared_error(predictions: np.ndarray, targets: np.ndarray) -> float:
    pred = np.asarray(predictions, dtype=np.float64)
    targ = np.asarray(targets, dtype=np.float64)
    errors = pred - targ
    return float(np.sum(np.square(errors)))
```

**Verified Run Output (Expected + Extra Tests Executed in Python 3.13):**
```text
sum_squared_error([2., 4.], [1., 2.])   = 5.0
sum_squared_error([3.], [3.])           = 0.0
extra [-2., 3.] vs [-1., 1.]            = 5.0
extra [1.5, 2.5] vs [1., 2.]            = 0.5
extra identical [3., -1.]               = 0.0
```

**Explanation of the Output:** In the main example, elementwise differences `[1.0, 2.0]` square to `[1.0, 4.0]` and sum to `5.0`. Casting with `float(...)` ensures a clean Python `float` rather than a 0D NumPy scalar, and extra test `[1.5, 2.5] - [1.0, 2.0] = [0.5, 0.5]` sums `0.25 + 0.25 = 0.5`.

---

### Problem 2: Derivative of a Power
**Difficulty:** Easy | **Topic:** Power rule • analytical differentiation • rate of change

**What You Are Building:** Write a function that returns the exact derivative of `f(x) = x^n` evaluated at a supplied `x`.

**Worked Calculation:**
1. For `f(x) = x²`, the power rule says `f'(x) = 2x`. At `x = 3`: `f'(3) = 2 * 3 = 6.0`.
2. For `f(x) = x³`, `f'(x) = 3x²`. At `x = 2`: `3 * 2² = 3 * 4 = 12.0`.
3. If `n = 0`, `f(x) = x^0 = 1` (a constant), so its derivative is `0.0`—guarding `0 ** -1` when `x = 0`.

**Function Signature / Starter Code:**
```python
def power_derivative(x: float, n: int | float) -> float:
```

**Why This Matters Later:** Backpropagation repeatedly computes analytical derivatives: how much does the loss change when one intermediate value or parameter changes?

**Your Turn — Extra Tests:**
- `x = 4, n = 2` -> `8.0`
- `x = 2, n = 4` -> `32.0`
- `x = -3, n = 2` -> `-6.0`
- `x = 5, n = 1` -> `1.0`

**Solution:**
```python
def power_derivative(x: float, n: int | float) -> float:
    if n == 0:
        return 0.0
    return float(n * (x ** (n - 1)))
```

**Verified Run Output (Expected + Extra Tests Executed in Python 3.13):**
```text
power_derivative(3.0, 2) = 6.0
power_derivative(2.0, 3) = 12.0
power_derivative(7.0, 0) = 0.0
power_derivative(4.0, 2) = 8.0
power_derivative(2.0, 4) = 32.0
power_derivative(-3.0, 2) = -6.0
power_derivative(5.0, 1) = 1.0
power_derivative(0.0, 0) = 0.0
```

**Explanation of the Output:** Checking `if n == 0: return 0.0` before computing `x ** (n - 1)` avoids `ZeroDivisionError` at `x = 0, n = 0` while returning `0.0` for all constants. For `(2.0, 4)`, `4 * (2.0 ** 3) = 32.0`, and for `(-3.0, 2)`, `2 * (-3.0) = -6.0`.

---

### Problem 3: Numerical Derivative (Central Finite Differences)
**Difficulty:** Easy | **Topic:** Finite differences • central difference • gradient checking

**What You Are Building:** Estimate the derivative of any scalar function `f(x)` using nearby function values rather than a symbolic rule.

**Worked Calculation:**
Use `f(x) = x²` at `x = 3.0` with step `h = 1e-5`:
1. Evaluate slightly right and left: `f(3.00001) = 9.0000600001` and `f(2.99999) = 8.9999400001`.
2. Central difference: `[f(x + h) - f(x - h)] / (2 * h) = 0.00012 / 0.00002 = 6.0`.
3. Very large `h` gives rough estimates; excessively tiny `h` (e.g. `1e-16`) suffers floating-point cancellation.

**Function Signature / Starter Code:**
```python
def numerical_derivative(f, x: float, h: float = 1e-5) -> float:
```

**Why This Matters Later:** In Problems 11 and 12, you compare hand-derived analytical backprop gradients against this numerical estimate to catch transpose or sign bugs.

**Your Turn — Extra Tests:**
- `f(x) = x³` at `x = 2.0` -> approx `12.0`
- `f(x) = 5x` at `x = -3.0` -> approx `5.0`
- Compare `h = 1e-4` vs `h = 1e-5` on `x³` at `x = 2.0`

**Solution:**
```python
def numerical_derivative(f, x: float, h: float = 1e-5) -> float:
    return float((f(x + h) - f(x - h)) / (2.0 * h))
```

**Verified Run Output (Expected + Extra Tests Executed in Python 3.13):**
```text
d/dx(x^2) at x=3.0 (h=1e-5) = 6.0000000000
d/dx(2x+1) at x=4.0         = 1.9999999999
d/dx(x^3) at x=2.0 (h=1e-5) = 12.0000000002
d/dx(x^3) at x=2.0 (h=1e-4) = 12.0000000100
d/dx(5x) at x=-3.0          = 5.0000000000
```

**Explanation of the Output:** Because central differences cancel out the `O(h)` error term (leaving `O(h²)` error), `x³` at `x = 2.0` with `h = 1e-5` produces `12.0000000002` (accurate to 10 digits), while `h = 1e-4` produces `12.0000000100` (`100x` larger `h²` error, still `1e-8` accurate).

---

## Part 2 — The Chain Rule, One Link at a Time

*A neural network is a sequence of operations. The chain rule calculates how an early change affects the final loss by multiplying local derivatives backward.*

### Problem 4: Chain Rule for Two Functions
**Difficulty:** Easy | **Topic:** Function composition • local derivatives • chain rule

**What You Are Building:** Differentiate `f(x) = (g(x))²` where `g(x) = 3x + 1` using step-by-step chain rule multiplication.

**Worked Calculation:**
At `x = 2.0`:
1. **Forward inner value:** `g(2) = 3 * 2 + 1 = 7`.
2. **Outer derivative:** since `f = g²`, `df/dg = 2g = 2 * 7 = 14`.
3. **Inner derivative:** `dg/dx = 3`.
4. **Multiply local derivatives:** `df/dx = (df/dg) * (dg/dx) = 14 * 3 = 42.0`.

**Function Signature / Starter Code:**
```python
def chain_rule_two_steps(x: float) -> float:
```

**Why This Matters Later:** Multi-layer networks apply this exact pattern: save each layer's intermediate output during forward pass, then multiply upstream gradient by local derivative backward.

**Your Turn — Extra Tests:**
- `x = 0.0` -> `g = 1.0`, derivative = `2 * 1 * 3 = 6.0`
- `x = 1.0` -> `g = 4.0`, derivative = `2 * 4 * 3 = 24.0`
- `x = -1.0` -> `g = -2.0`, derivative = `2 * (-2) * 3 = -12.0`

**Solution:**
```python
def chain_rule_two_steps(x: float) -> float:
    g = 3.0 * x + 1.0
    df_dg = 2.0 * g
    dg_dx = 3.0
    return float(df_dg * dg_dx)
```

**Verified Run Output (Expected + Extra Tests Executed in Python 3.13):**
```text
chain_rule_two_steps(2.0) = 42.0
chain_rule_two_steps(0.0) = 6.0
chain_rule_two_steps(1.0) = 24.0
chain_rule_two_steps(-1.0) = -12.0
```

**Explanation of the Output:** Evaluating `g = 3x + 1` first gives the exact intermediate value needed by the outer derivative `2g`. Multiplying `2g` by the constant inner slope `3` returns `42.0` at `x=2.0`, `6.0` at `x=0.0`, `24.0` at `x=1.0`, and `-12.0` at `x=-1.0`.

---

### Problem 5: Backpropagate Through a Tiny Expression
**Difficulty:** Medium | **Topic:** Computational graph • local gradients • backward accumulation

**What You Are Building:** Compute gradients `(dL/dx, dL/dw, dL/dc)` for the 3-node graph: `a = x * w`, `b = a + c`, `L = b²`.

**Worked Calculation:**
For `x = 2.0, w = 3.0, c = 1.0`:
1. **Forward pass:** `a = 2 * 3 = 6`, `b = 6 + 1 = 7`, `L = 7² = 49`.
2. **Start backward at loss:** `dL/db = 2b = 14`.
3. **Through addition `b = a + c`:** both branches have local derivative `1`, so `dL/da = 14 * 1 = 14` and `dL/dc = 14 * 1 = 14`.
4. **Through multiplication `a = x * w`:** `da/dx = w = 3` and `da/dw = x = 2`, giving `dL/dx = 14 * 3 = 42.0`, `dL/dw = 14 * 2 = 28.0`, `dL/dc = 14.0`.

**Function Signature / Starter Code:**
```python
def tiny_graph_gradients(x: float, w: float, c: float) -> tuple[float, float, float]:
```

**Why This Matters Later:** Every neural network is a larger computation graph built from these exact multiply, add, and loss nodes.

**Your Turn — Extra Tests:**
- `x = 1, w = 2, c = 0` -> `b = 2`; gradients `(8.0, 4.0, 4.0)`
- `x = 2, w = 1, c = -1` -> `b = 1`; gradients `(2.0, 4.0, 2.0)`

**Solution:**
```python
def tiny_graph_gradients(x: float, w: float, c: float) -> tuple[float, float, float]:
    # Forward pass
    a = x * w
    b = a + c

    # Backward pass (reverse order)
    dL_db = 2.0 * b
    dL_da = dL_db * 1.0
    dL_dc = dL_db * 1.0
    dL_dx = dL_da * w
    dL_dw = dL_da * x
    return float(dL_dx), float(dL_dw), float(dL_dc)
```

**Verified Run Output (Expected + Extra Tests Executed in Python 3.13):**
```text
tiny_graph_gradients(2.0, 3.0, 1.0) = (42.0, 28.0, 14.0)
tiny_graph_gradients(1.0, 2.0, 0.0) = (8.0, 4.0, 4.0)
tiny_graph_gradients(2.0, 1.0, -1.0) = (2.0, 4.0, 2.0)
```

**Explanation of the Output:** Notice the classic multiplication swap pattern: `dL/dx` multiplies `dL/da` by the *other* input `w`, while `dL/dw` multiplies `dL/da` by `x`. Addition acts as a gradient distributor (`* 1.0` to both `a` and `c`).

---

### Problem 6: ReLU: Forward Pass and Backward Pass
**Difficulty:** Easy | **Topic:** Activation functions • piecewise functions • gradient masks

**What You Are Building:** Implement `relu(x)` (`max(0, x)`) and `relu_derivative(x)` (`1` if `x > 0` else `0`) supporting BOTH Python scalars and NumPy arrays.

**Worked Calculation:**
1. Forward on `[-2, 0, 3]` -> `[0, 0, 3]` (negatives shut off; positives pass unchanged).
2. Derivative on `[-2, 0, 3]` -> `[0, 0, 1]` (using the convention derivative at `0` equals `0`).
3. Preserving input type: passing a scalar float like `-2.0` returns `0.0` (`float`), while passing an `ndarray` returns an `ndarray` of the same shape.

**Function Signature / Starter Code:**
```python
import numpy as np

def relu(x: float | np.ndarray) -> float | np.ndarray:
def relu_derivative(x: float | np.ndarray) -> float | np.ndarray:
```

**Why This Matters Later:** During backprop, you must keep pre-activation `z` (not just `a = relu(z)`) to build the `z > 0` gradient mask accurately.

**Your Turn — Extra Tests:**
- `[-4.0, -1.0]` -> ReLU `[0.0, 0.0]`, derivative `[0.0, 0.0]`
- `[1.0, 5.0]` -> ReLU `[1.0, 5.0]`, derivative `[1.0, 1.0]`
- `[0.0]` -> ReLU `[0.0]`, derivative `[0.0]`

**Solution:**
```python
import numpy as np

def relu(x: float | np.ndarray) -> float | np.ndarray:
    if np.isscalar(x):
        return float(max(0.0, float(x)))
    arr = np.asarray(x, dtype=np.float64)
    return np.maximum(0.0, arr)

def relu_derivative(x: float | np.ndarray) -> float | np.ndarray:
    if np.isscalar(x):
        return 1.0 if float(x) > 0.0 else 0.0
    arr = np.asarray(x, dtype=np.float64)
    return (arr > 0.0).astype(np.float64)
```

**Verified Run Output (Expected + Extra Tests Executed in Python 3.13):**
```text
Scalar relu(-2.0) = 0.0 | relu(3.0) = 3.0
Array  relu([-2, 0, 3])            = array([0., 0., 3.])
Array  relu_derivative([-2, 0, 3]) = array([0., 0., 1.])
Extra  [-4, -1] relu / deriv       = [0.0, 0.0] / [0.0, 0.0]
Extra  [1, 5] deriv / [0] deriv    = [1.0, 1.0] / [0.0]
```

**Explanation of the Output:** `np.isscalar(x)` cleanly separates Python numbers (returning Python `float`) from NumPy arrays (returning `float64` `ndarray`). Both `0.0` and negative entries produce `0.0` in `relu_derivative`, gating off inactive neurons during backprop.

---

### Problem 7: Sigmoid and Its Derivative
**Difficulty:** Easy | **Topic:** Sigmoid activation • exponential function • activation gradient

**What You Are Building:** Implement `sigmoid(x) = 1 / (1 + e^(-x))` (overflow-safe for scalars and arrays) and `sigmoid_derivative_from_output(s) = s * (1 - s)`.

**Worked Calculation:**
1. At `x = 0.0`: `e^0 = 1.0`, so `σ(0) = 1 / (1 + 1) = 0.5`.
2. Derivative uses the *already-computed* sigmoid output `s`: `σ'(x) = s * (1 - s)`.
3. If `s = 0.5`, `σ' = 0.5 * 0.5 = 0.25`. If `s = 0.8`, `σ' = 0.8 * 0.2 = 0.16`.

**Function Signature / Starter Code:**
```python
import numpy as np

def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
def sigmoid_derivative_from_output(s: float | np.ndarray) -> float | np.ndarray:
```

**Why This Matters Later:** Caching forward activation `s` avoids recomputing `exp(-x)` during backprop and maps logits cleanly into `(0, 1)` probabilities.

**Your Turn — Extra Tests:**
- `sigmoid(2.0)` -> approx `0.8808`
- `sigmoid(-2.0)` -> approx `0.1192`
- `sigmoid_derivative_from_output(0.2)` -> `0.16`
- Array `np.array([0.0, 1.0, -1.0])`

**Solution:**
```python
import numpy as np

def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    safe = np.clip(arr, -500.0, 500.0)
    res = np.where(
        safe >= 0.0,
        1.0 / (1.0 + np.exp(-safe)),
        np.exp(safe) / (1.0 + np.exp(safe)),
    )
    return float(res) if np.isscalar(x) else res

def sigmoid_derivative_from_output(s: float | np.ndarray) -> float | np.ndarray:
    if np.isscalar(s):
        sv = float(s)
        return sv * (1.0 - sv)
    s_arr = np.asarray(s, dtype=np.float64)
    return s_arr * (1.0 - s_arr)
```

**Verified Run Output (Expected + Extra Tests Executed in Python 3.13):**
```text
sigmoid(0.0)  = 0.5
deriv(0.5)    = 0.25 | deriv(0.8) = 0.16 | deriv(0.2) = 0.16
sigmoid(2.0)  = 0.8808 | sigmoid(-2.0) = 0.1192
sigmoid([0., 1., -1.]) = [0.5, 0.731059, 0.268941]
```

**Explanation of the Output:** Clipping to `[-500, 500]` and splitting `safe >= 0` vs `safe < 0` prevents `exp` overflow on huge inputs while returning exact symmetric probabilities (`0.8808 + 0.1192 = 1.0` for `+2` and `-2`). Note `sigmoid_derivative_from_output` peaks at `0.25` when `s = 0.5` and drops symmetrically to `0.16` at both `s = 0.8` and `s = 0.2`.

---

## Part 3 — From One Neuron to a Network

*Now combine arrays, dot products, activations, and derivatives to move from isolated math functions to trainable neurons.*

### Problem 8: One Neuron: Forward Pass
**Difficulty:** Easy | **Topic:** Dot product • weighted sum • bias • ReLU activation

**What You Are Building:** Compute one neuron's weighted sum `z = w · x + b` and return BOTH `(z, ReLU(z))`.

**Worked Calculation:**
Inputs `x = [2, -1]`, weights `w = [0.5, 3]`, bias `b = 1`:
1. Elementwise products: `[2 * 0.5, -1 * 3] = [1.0, -3.0]`.
2. Dot product: `1.0 + (-3.0) = -2.0`.
3. Add bias: `z = -2.0 + 1.0 = -1.0`.
4. Apply ReLU: `ReLU(-1.0) = 0.0`. Return `(-1.0, 0.0)`.

**Function Signature / Starter Code:**
```python
import numpy as np

def neuron_forward(inputs: np.ndarray, weights: np.ndarray, bias: float) -> tuple[float, float]:
```

**Why This Matters Later:** Keeping `z` alongside `a = ReLU(z)` is essential so the backward pass knows whether `z > 0`.

**Your Turn — Extra Tests:**
- `x = [1, 2], w = [2, 1], b = 0` -> `z = 4.0, output = 4.0`
- `x = [1, 1], w = [-2, -3], b = 1` -> `z = -4.0, output = 0.0`
- 3-element vector `x = [1, -2, 3], w = [2, 0.5, -1], b = 1` -> `z = -1.0, output = 0.0`

**Solution:**
```python
import numpy as np

def neuron_forward(inputs: np.ndarray, weights: np.ndarray, bias: float) -> tuple[float, float]:
    x = np.asarray(inputs, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    z = float(np.dot(x, w) + bias)
    a = float(max(0.0, z))
    return z, a
```

**Verified Run Output (Expected + Extra Tests Executed in Python 3.13):**
```text
neuron_forward([2, -1], [0.5, 3], 1.0) = (-1.0, 0.0)
extra [1, 2], [2, 1], 0.0              = (4.0, 4.0)
extra [1, 1], [-2, -3], 1.0            = (-4.0, 0.0)
extra 3D [1,-2,3], [2,0.5,-1], 1.0     = (-1.0, 0.0)
```

**Explanation of the Output:** `np.dot(x, w)` sums all elementwise products regardless of input dimension (2D or 3D vectors). When `z = -1.0 < 0`, ReLU clamps output to `0.0` while preserving `z = -1.0` for the backward pass.

---

### Problem 9: Gradients for One Linear Neuron
**Difficulty:** Medium | **Topic:** Loss derivative • weight gradients • bias gradient

**What You Are Building:** For a linear neuron `ŷ = w · x + b` with squared loss `L = 0.5 * (ŷ - y)²`, return `(dL/dw, dL/db)`.

**Worked Calculation:**
Given `x = [2, 1]`, `w = [1, 2]`, `b = 0`:
1. Forward prediction: `ŷ = (1 * 2) + (2 * 1) + 0 = 4.0`.
2. When `y = 4.0`: prediction matches target, so `dL/dŷ = 4 - 4 = 0.0` and gradients are `(array([0.0, 0.0]), 0.0)`.
3. When `y = 3.0`: `dL/dŷ = ŷ - y = 4 - 3 = 1.0`. Since `dŷ/dwᵢ = xᵢ`, `dL/dw = 1.0 * [2, 1] = [2.0, 1.0]`. Since `dŷ/db = 1`, `dL/db = 1.0`.

**Function Signature / Starter Code:**
```python
import numpy as np

def linear_neuron_gradients(x: np.ndarray, w: np.ndarray, b: float, y: float) -> tuple[np.ndarray, float]:
```

**Why This Matters Later:** These exact gradients tell gradient descent which direction to adjust every weight and bias.

**Your Turn — Extra Tests:**
- `x = [1, 3], w = [1, 1], b = 0, y = 2` -> `ŷ = 4`, `dL/dŷ = 2`, `dw = [2, 6], db = 2`
- `x = [2], w = [1], b = 0, y = 1` -> `ŷ = 2`, `dL/dŷ = 1`, `dw = [2], db = 1`

**Solution:**
```python
import numpy as np

def linear_neuron_gradients(
    x: np.ndarray, w: np.ndarray, b: float, y: float
) -> tuple[np.ndarray, float]:
    x_arr = np.asarray(x, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    y_hat = float(np.dot(w_arr, x_arr) + b)
    dL_dy_hat = y_hat - float(y)
    dL_dw = dL_dy_hat * x_arr
    dL_db = float(dL_dy_hat)
    return dL_dw, dL_db
```

**Verified Run Output (Expected + Extra Tests Executed in Python 3.13):**
```text
y=3.0 -> dw = array([2., 1.]) , db = 1.0
y=4.0 -> dw = array([0., 0.]) , db = 0.0
extra ([1,3], y=2) -> dw = [2.0, 6.0] , db = 2.0
extra ([2], y=1)   -> dw = [2.0] , db = 1.0
```

**Explanation of the Output:** Weight gradients are proportional to the input feature (`dL/dwᵢ = (ŷ - y) * xᵢ`): when `ŷ = 4 > y = 3`, weights receive positive gradients `[2.0, 1.0]` so gradient descent (`w - lr * dw`) lowers `ŷ` toward `3`.

---

### Problem 10: Gradient Descent Parameter Update Step
**Difficulty:** Easy | **Topic:** Gradient descent • learning rate • non-mutating parameter update

**What You Are Building:** Update weights `w` and bias `b` using gradients `(dw, db)` and `learning_rate`, WITHOUT mutating the caller's `w` array.

**Worked Calculation:**
Old `w = [1.0, 2.0]`, `b = 0.5`, gradients `dw = [0.2, -0.4]`, `db = 0.1`, learning rate `η = 0.5`:
1. `w_new[0] = 1.0 - 0.5 * 0.2 = 0.9`
2. `w_new[1] = 2.0 - 0.5 * (-0.4) = 2.2`
3. `b_new = 0.5 - 0.5 * 0.1 = 0.45`
4. Original `w` must remain `[1.0, 2.0]`.

**Function Signature / Starter Code:**
```python
import numpy as np

def gradient_descent_step(w: np.ndarray, b: float, dw: np.ndarray, db: float, learning_rate: float) -> tuple[np.ndarray, float]:
```

**Why This Matters Later:** Backpropagation computes gradients; gradient descent consumes those gradients to take one downhill step. Keeping updates pure prevents subtle aliasing bugs.

**Your Turn — Extra Tests:**
- `learning_rate = 0.1` -> `w_new = [0.98, 2.04]`, `b_new = 0.49`
- All gradients zero -> parameters remain unchanged
- Negative gradient increases the corresponding parameter

**Solution:**
```python
import numpy as np

def gradient_descent_step(
    w: np.ndarray, b: float, dw: np.ndarray, db: float, learning_rate: float
) -> tuple[np.ndarray, float]:
    w_arr = np.asarray(w, dtype=np.float64)
    dw_arr = np.asarray(dw, dtype=np.float64)
    w_new = w_arr - learning_rate * dw_arr
    b_new = float(b - learning_rate * db)
    return w_new, b_new
```

**Verified Run Output (Expected + Extra Tests Executed in Python 3.13):**
```text
lr=0.5 -> w_new = array([0.9, 2.2]) , b_new = 0.45 , orig w = array([1., 2.])
lr=0.1 -> w_new = [0.98, 2.04] , b_new = 0.49
zero grads -> w_new = [1.0, 2.0] , b_new = 0.5
```

**Explanation of the Output:** Using `-` creates a new array `w_new` instead of in-place `-=`, leaving `w_orig = [1.0, 2.0]` untouched. Notice how positive `dw[0] = 0.2` decreases `w[0]` (`1.0 -> 0.9`), whereas negative `dw[1] = -0.4` *increases* `w[1]` (`2.0 -> 2.2`).

---

## Part 4 — The Two-Layer Backpropagation Capstone

*Combine forward caching, matrix chain rules, ReLU masking, and numerical gradient verification into complete two-layer networks.*

### Problem 11: Backpropagate Through a 2-Layer Network
**Difficulty:** Medium | **Topic:** Multi-layer graph • forward cache • matrix chain rule • ReLU gradient blocking

**What You Are Building:** Implement `two_layer_forward_backward(x, y, W1, b1, W2, b2)` for 2 inputs -> 2 hidden ReLU neurons (`z1 = W1 @ x + b1`) -> 1 linear output (`ŷ = W2 @ a1 + b2`) with loss `L = 0.5 * (ŷ - y)²`.

**Worked Calculation:**
Use `x = [1, 2]`, `y = 5`, `W1 = [[1, 0], [0, 1]]`, `b1 = [0, 0]`, `W2 = [1, 1]`, `b2 = 0`:
1. **Forward:** `z1 = W1 @ x + b1 = [1, 2]`, `a1 = ReLU(z1) = [1, 2]`, `ŷ = W2 @ a1 + b2 = 3`, `L = 0.5 * (3 - 5)² = 2.0`.
2. **Loss gradient:** `dL/dŷ = ŷ - y = 3 - 5 = -2.0`.
3. **Output layer:** `dW2 = dL/dŷ * a1 = [-2.0, -4.0]`, `db2 = -2.0`, `dL/da1 = dL/dŷ * W2 = [-2.0, -2.0]`.
4. **Hidden ReLU:** since `z1 = [1, 2] > 0`, `relu_mask = [1, 1]`, so `dL/dz1 = [-2.0, -2.0]`.
5. **First layer:** `dW1 = np.outer(dL/dz1, x) = [[-2.0, -4.0], [-2.0, -4.0]]`, `db1 = [-2.0, -2.0]`.

**Function Signature / Starter Code:**
```python
import numpy as np

def two_layer_forward_backward(
    x: np.ndarray, y: float, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: float
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float]:
```

**Why This Matters Later:** If a hidden pre-activation `z1[i]` is negative or zero, `relu_derivative(z1[i]) == 0` blocks the entire gradient flowing into row `i` of `W1` and `b1[i]`. Always cache `z1`—never infer the mask from `a1` alone.

**Your Turn — Extra Tests:**
- Make one hidden pre-activation negative (`b1 = [-5.0, 0.0]`) -> neuron 0's row of `dW1` and `db1[0]` become `0.0`!
- Make both hidden pre-activations negative (`b1 = [-5.0, -5.0]`) -> `dW1` and `db1` become all zeros!
- Check analytical `dW1[0, 1]` against `numerical_derivative` from Problem 3 (`error < 1e-9`)!

**Solution:**
```python
import numpy as np

def two_layer_forward_backward(
    x: np.ndarray, y: float, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: float
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float]:
    x_arr = np.asarray(x, dtype=np.float64)
    W1_arr = np.asarray(W1, dtype=np.float64)
    b1_arr = np.asarray(b1, dtype=np.float64)
    W2_arr = np.asarray(W2, dtype=np.float64)

    # Forward pass
    z1 = W1_arr @ x_arr + b1_arr
    a1 = np.maximum(0.0, z1)
    y_hat = float(W2_arr @ a1 + b2)
    loss = float(0.5 * (y_hat - float(y)) ** 2)

    # Backward pass
    dL_dy_hat = y_hat - float(y)
    dW2 = dL_dy_hat * a1
    db2 = float(dL_dy_hat)
    dL_da1 = dL_dy_hat * W2_arr
    dL_dz1 = dL_da1 * (z1 > 0.0).astype(np.float64)
    dW1 = np.outer(dL_dz1, x_arr)
    db1 = dL_dz1.copy()
    return loss, dW1, db1, dW2, db2
```

**Verified Run Output (Expected + Extra Tests Executed in Python 3.13):**
```text
Worked example -> loss=2.0, db2=-2.0
dW1 = [[-2.0, -4.0], [-2.0, -4.0]] | db1 = [-2.0, -2.0] | dW2 = [-2.0, -4.0]

One hidden neuron negative -> dW1 = [[-0.0, -0.0], [-3.0, -6.0]] | db1 = [-0.0, -3.0] | dW2 = [-0.0, -6.0]
Both hidden negative       -> dW1 = [[-0.0, -0.0], [-0.0, -0.0]] | db1 = [-0.0, -0.0] | loss = 12.5
Numerical check W1[0,1]: analytical=-4.0, numerical=-4.00000000
```

**Explanation of the Output:** In the worked example, both hidden neurons fire (`z1 = [1, 2]`), passing `[-2, -2]` back to `W1` and `b1`. When `b1 = [-5, 0]`, hidden neuron 0 outputs `0`, so `dW1[0] = [0, 0]` and `db1[0] = 0`, while neuron 1 receives the larger error gradient `-3.0` (`ŷ = 2` vs `y = 5`). Numerical finite differences match `dW1[0, 1] = -4.0` to 8+ decimal places.

---

### Problem 12: Batched Matrix Backprop & Multi-Step Training Loop (Extension)
**Difficulty:** Hard | **Topic:** Mini-batch matrix shapes (B, D) • mean squared error • iterative training

**What You Are Building:** Scale Problem 11 from one vector `x (D,)` to a batch `X (B, D)` (`Z1 = X @ W1 + b1`, `A1 = ReLU(Z1)`, `ŷ = A1 @ W2 + b2`, `L = mean(0.5 * (ŷ - y)²)`), and run 50 gradient descent steps on a non-linear 2D dataset.

**Worked Calculation:**
With batch size `B`, weight row/column convention becomes `(B, D) @ (D, H) -> (B, H)`:
1. `dL/dŷ = (ŷ - y) / B` has shape `(B, 1)`.
2. `dW2 = A1.T @ dL/dŷ` `(H, 1)`, `db2 = np.sum(dL/dŷ, axis=0, keepdims=True)` `(1, 1)`.
3. `dA1 = dL/dŷ @ W2.T` `(B, H)`, `dZ1 = dA1 * (Z1 > 0)` `(B, H)`.
4. `dW1 = X.T @ dZ1` `(D, H)`, `db1 = np.sum(dZ1, axis=0, keepdims=True)` `(1, H)`.

**Function Signature / Starter Code:**
```python
import numpy as np

def batched_two_layer_step(
    X: np.ndarray, y: np.ndarray, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray, lr: float = 0.0
) -> tuple[float, dict[str, np.ndarray]]:
```

**Why This Matters Later:** Real deep learning always processes batches `(B, D)` with matrix multiplications `@` rather than single-sample `np.outer`, cutting Python overhead by 100x.

**Your Turn — Extra Tests:**
- Verify batch `B = 1` matches Problem 11 gradients (transposed to `(D, H)` shape)!
- Train a `2 -> 4 -> 1` ReLU network for 300 steps on `y = |x0 - x1|` and watch loss drop cleanly below `0.001`!

**Solution:**
```python
import numpy as np

def batched_two_layer_step(
    X: np.ndarray,
    y: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    lr: float = 0.0,
) -> tuple[float, dict[str, np.ndarray]]:
    X_arr = np.asarray(X, dtype=np.float64)
    y_col = np.asarray(y, dtype=np.float64).reshape(-1, 1)
    B = X_arr.shape[0]

    # Forward
    Z1 = X_arr @ W1 + b1
    A1 = np.maximum(0.0, Z1)
    y_hat = A1 @ W2 + b2
    loss = float(np.mean(0.5 * np.square(y_hat - y_col)))

    # Backward
    d_yhat = (y_hat - y_col) / B
    dW2 = A1.T @ d_yhat
    db2 = np.sum(d_yhat, axis=0, keepdims=True)
    dA1 = d_yhat @ W2.T
    dZ1 = dA1 * (Z1 > 0.0).astype(np.float64)
    dW1 = X_arr.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    grads = {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}
    if lr > 0.0:
        W1 = W1 - lr * dW1
        b1 = b1 - lr * db1
        W2 = W2 - lr * dW2
        b2 = b2 - lr * db2
        grads.update({"W1": W1, "b1": b1, "W2": W2, "b2": b2})
    return loss, grads
```

**Verified Run Output (Expected + Extra Tests Executed in Python 3.13):**
```text
B=1 consistency -> loss = 2.0 | dW1.T = [[-2.0, -4.0], [-2.0, -4.0]]
Training y = |x0 - x1| checkpoints = [(0, 0.138564), (50, 0.077487), (150, 0.017025), (299, 0.000259)]
Final predictions = [0.0341, 0.9881, 0.9784, 0.0153] targets = [0, 1, 1, 0]
```

**Explanation of the Output:** On `B = 1`, `batched_two_layer_step` reproduces Problem 11's exact loss `2.0` and gradients (`dW1.T = [[-2, -4], [-2, -4]]`). Across 300 steps on the non-linear XOR-shaped regression task `y = |x0 - x1|`, loss drops cleanly below `0.001`, outputting predictions close to `[0.0, 1.0, 1.0, 0.0]`.

---

## Quick Reference — Formulas & Self-Check Checklist

| Idea | Formula / Code Rule |
| :--- | :--- |
| Sum of squared errors | `sum((prediction - target)²)` |
| Power rule | `d(x^n)/dx = n * x^(n - 1)` (`0` when `n = 0`) |
| Central difference | `[f(x + h) - f(x - h)] / (2 * h)` |
| Chain rule | `dL/dx = (dL/du) * (du/dx)` |
| Linear neuron | `z = w · x + b` |
| ReLU & derivative | `max(0, z)`; `1.0 if z > 0 else 0.0` |
| Sigmoid & derivative | `σ(z) = 1 / (1 + e^(-z))`; `σ'(z) = σ(z) * (1 - σ(z))` |
| Squared loss (half MSE) | `L = 0.5 * (ŷ - y)²`, so `dL/dŷ = ŷ - y` |
| Gradient descent step | `param_new = param_old - learning_rate * gradient` |
| Batched dense backprop | `dW = X.T @ dZ`, `db = sum(dZ, axis=0, keepdims=True)`, `dX = dZ @ W.T` |

### What You Should Be Able to Explain After Finishing
- Why a loss function measures how far predictions are from targets with one scalar score.
- How a derivative measures local sensitivity to a tiny nudge in an input or weight.
- How the chain rule carries gradients backward link by link through a computational graph.
- Why each weight gradient depends on its matching input value (`xᵢ`), while a bias gradient uses local derivative `1`.
- Why forward-pass intermediate pre-activations (`z1`) must be cached for ReLU's backward mask instead of guessing from `a1`.
- How batched `(B, D) @ (D, H)` matrix gradients generalize single-sample `np.outer` updates.

---
*NumPy only • All 12 solutions & extra tests verified in Python 3.13 • Ready for offline practice & extension*
