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
