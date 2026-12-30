# Predicting free fall with PyTorch

> **This is a learning exercise**, not a finished project. The code can be improved: see [Limitations and possible improvements](#limitations-and-possible-improvements).

The goal is to compare three neural networks that learn the height `y(t)` of an object thrown upwards, from 30 noisy measurements taken between 0 and 1.5 s:

- a **network without physics** (MLP), trained on the measurements only;
- a **PINN** (physics-informed neural network), which must also satisfy the equation of motion `d²y/dt² = −g`;
- a **PINN with unknown g**, which is only told that the acceleration is constant, not its value. Its physics loss is the variance of `d²y/dt²` over the collocation points.

The measurements are simulated with `y(t) = h₀ + v₀t − ½gt²`, where `h₀ = 1.5 m`, `v₀ = 8 m/s` and `g = 9.81 m/s²`, plus Gaussian noise with a standard deviation of 0.05 m for the MLP and 0.1 m for the two PINNs.

## Results

| | Network without physics | PINN | PINN with unknown g |
|---|---|---|---|
| Notebook | `simpleMLP.ipynb` | `simplePINN.ipynb` | `NewPINN.ipynb` |
| Measurement noise (standard deviation) | 0.05 m | 0.1 m | 0.1 m |
| RMS error on height | 6.5 m (0 to 3 s) | 0.14 m (0 to 4 s) | 0.17 m (0 to 3 s) |
| Maximum deviation from −g, 0 to 3 s | 16.2 m/s² | 0.15 m/s² | 0.35 m/s² |

All three networks fit the measurements well. Beyond 1.5 s, the network without physics drifts away from the exact solution, while both PINNs stay close to it, even when the value of g is not given.

| | Height | Acceleration |
|---|---|---|
| Network without physics | ![Height predicted by the network without physics](mlp_freefall.png) | ![Acceleration predicted by the network without physics](mlp_freefall_acceleration.png) |
| PINN | ![Height predicted by the PINN](pinn_freefall.png) | ![Acceleration predicted by the PINN](pinn_freefall_acceleration.png) |
| PINN with unknown g | ![Height predicted by the PINN with unknown g](new_pinn_freefall.png) | ![Acceleration predicted by the PINN with unknown g](new_pinn_freefall_acceleration.png) |

## Running the notebooks

You need Python 3.15 or later and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Then open `simpleMLP.ipynb`, `simplePINN.ipynb` or `NewPINN.ipynb` with the kernel from the `.venv` environment, for example in VS Code.

## Limitations and possible improvements

- **The comparison is not fair.** The MLP is trained with plain gradient descent for 1,000 iterations, the PINNs with Adam for 10,000. The PINNs also use smaller hidden layers (8 neurons instead of 32) and noisier measurements. All three should share the same settings.
- **The PINNs do not extrapolate freely.** The physics term is applied up to 4 s (PINN) or 3 s (PINN with unknown g), so over the whole range where each one is evaluated.
- **The RMS errors cover different durations** (3 s or 4 s). The ranges with and without measurements should also be reported separately.
- **Only one random seed is tested.** Several runs would show how much the results vary.
- **The weight of the physics term** (`lam = 0.15`) has not been studied.
- **Some code is duplicated** between the notebooks: data, network and derivatives.
