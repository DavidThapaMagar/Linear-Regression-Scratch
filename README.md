# Linear Regression

> Supervised ML — predicting a continuous value from input features

---

## The Goal

Given data pairs where `x` is the input feature and `y` is the target output, linear regression learns a function that predicts `y` from `x`.

**Example:** house size (`x`) → house price (`y`)

---

## The Model

For simple linear regression (one feature):

ŷ = mx + b

| Symbol | Name | Description |
|--------|------|-------------|
| `m` | Slope | How much `y` changes when `x` increases by 1 |
| `b` | Intercept | Predicted `y` when `x = 0` |
| `ŷ` | Prediction | The model's output |

> **"Training"** means choosing the best values of `m` and `b` so that predictions `ŷ` are as close as possible to the true values `y`.

---

## Loss / Cost Function

We measure how "close" predictions are using **Mean Squared Error (MSE)**:

$$MSE = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

> Squaring penalizes large errors more heavily and keeps everything positive.

---

## Finding the Best Parameters

| Approach | Also Known As | Best For |
|----------|--------------|----------|
| **Closed-form solution** | Normal Equation | Exact formula — works well for small/medium problems |
| **Gradient Descent** | Iterative optimization | Scalable — common in ML for large datasets |
