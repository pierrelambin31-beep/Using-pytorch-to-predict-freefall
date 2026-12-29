# Predicting free fall with PyTorch

> **This is a learning exercise**, not a finished project. The code can be improved: see [Limitations and possible improvements](#limitations-and-possible-improvements).

The goal is to compare two neural networks that learn the height `y(t)` of an object thrown upwards, from 30 noisy measurements taken between 0 and 1.5 s:

- a **network without physics** (MLP), trained on the measurements only;
- a **PINN** (physics-informed neural network), which must also satisfy the equation of motion `d²y/dt² = −g`.

The measurements are simulated with `y(t) = h₀ + v₀t − ½gt²`, where `h₀ = 1.5 m`, `v₀ = 8 m/s` and `g = 9.81 m/s²`, plus Gaussian noise with a standard deviation of 0.05 m.

## Results

| | Network without physics | PINN |
|---|---|---|
| RMS error on height | 6.5 m (0 to 3 s) | 0.056 m (0 to 4 s) |
| Maximum deviation from −g, 0 to 3 s | 16.2 m/s² | 0.23 m/s² |

Both networks fit the measurements well. Beyond 1.5 s, the network without physics drifts away from the exact solution, while the PINN stays close to it.

| Network without physics | PINN |
|---|---|
| ![Height predicted by the network without physics](mlp_freefall.png) | ![Height predicted by the PINN](pinn_freefall.png) |
| ![Acceleration predicted by the network without physics](mlp_freefall_acceleration.png) | ![Acceleration predicted by the PINN](pinn_freefall_acceleration.png) |

## Running the notebooks

You need Python 3.15 or later and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Then open `simpleMLP.ipynb` or `simplePINN.ipynb` with the kernel from the `.venv` environment, for example in VS Code.

## Limitations and possible improvements

- **The comparison is not fair.** The MLP is trained with plain gradient descent for 1,000 iterations, the PINN with Adam for 10,000. Both should use the same optimizer and number of iterations.
- **The PINN does not extrapolate freely.** The equation is enforced up to 4 s, so over the whole range where it is evaluated.
- **The RMS errors cover different durations** (3 s and 4 s). The ranges with and without measurements should also be reported separately.
- **Only one random seed is tested.** Several runs would show how much the results vary.
- **The weight of the physics term** (`lam = 0.15`) has not been studied.
- **Some code is duplicated** between the notebooks: data, network and derivatives.
