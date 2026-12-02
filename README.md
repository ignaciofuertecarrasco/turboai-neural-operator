<!-- header:start -->
<p align="center">
  <img src="assets/banner.png" alt="turboai-neural-operator" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ignaciofuertecarrasco/turboai-neural-operator/actions/workflows/ci.yml"><img src="https://github.com/ignaciofuertecarrasco/turboai-neural-operator/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch CPU">
  <img src="https://img.shields.io/badge/NVIDIA-PhysicsNeMo%20FNO-76B900?logo=nvidia&logoColor=white" alt="NVIDIA PhysicsNeMo FNO">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-16a34a" alt="license MIT"></a>
</p>

<p align="center">
  <sub>Part of <a href="https://ignaciofuertecarrasco.github.io/cax-portfolio/"><b>One turbine vane, the whole CAX chain</b></a>: twelve small open-source projects around one public turbine benchmark</sub><br>
  <sub><a href="https://github.com/ignaciofuertecarrasco/TurboAI">CFD</a> · <a href="https://github.com/ignaciofuertecarrasco/openfoam-viscous-work">viscous work</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-surrogates">surrogates</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-shape-ml">shape ML</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-damage">damage</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-agent">agent</a> · <a href="https://github.com/ignaciofuertecarrasco/vane-thermomech">CAD → FEA → CAM</a> · <a href="https://github.com/ignaciofuertecarrasco/cax-components">components</a> · <a href="https://github.com/ignaciofuertecarrasco/vane-incidence">incidence</a> · <b>neural operator</b> · <a href="https://github.com/ignaciofuertecarrasco/turboai-multifidelity">multi-fidelity</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-agent-eval">agent evaluation</a></sub>
</p>
<!-- header:end -->

**A Fourier neural operator (NVIDIA PhysicsNeMo) that predicts the whole flow field of the LS-89 turbine cascade
from the blade geometry alone, trained on 128 OpenFOAM solutions and compared with a POD-GP baseline and the
MeshGraphNet of turboai-shape-ml, on blades from the shape family and on blades with local bumps.**

<!-- glance:start -->
## At a glance

| **2.5 %** | **2× / 3-4×** | **2.9 %** | **27 ms** |
|:-:|:-:|:-:|:-:|
| relative error of the Mach field on unseen blades | more accurate than a POD-GP, whole passage / near the wall | on blades with local bumps, which the shape parameters cannot describe | per blade, against minutes for a CFD run |
<!-- glance:end -->


![CFD, neural operator and errors on an unseen blade and on a blade with a bump](results/figures/fields.png)

## The question

The surrogates of turboai-shape-ml need the six shape parameters of the blade family, so they cannot see a blade that
the family cannot describe, for example one with a local bump. A neural operator learns a map between functions, here
from a description of the geometry to the flow field, so it can in principle be applied to any outline. Is it
accurate enough, and does it hold for blades outside the family?

## How it works

* **Data**: the 176 OpenFOAM solutions of the shape data set of TurboAI (128 training blades, 32 test blades of the
  family, 16 blades with a local bump or dent), each interpolated from the cell centres onto a regular grid of
  128 × 104 points covering one pitch and 70 mm in x around the blade. The cascade is periodic in y, so the grid is
  too, which suits the Fourier layers.
* **Inputs**: the signed distance to the blade surface (negative inside), a fluid mask, and the exit Mach number and
  inlet angle as constant channels. The shape parameters are *not* inputs.
* **Outputs**: Mach number, p/P0, Ux/a0 and Uy/a0, the same quantities as the MeshGraphNet.
* **Model**: `physicsnemo.models.fno.FNO`, 4 Fourier layers, 16 × 16 modes, 32 channels (4.2 M parameters), trained for
  500 epochs with the mean squared error over fluid points (50 minutes on 10 CPU cores, no GPU). Prediction: 27 ms per
  blade.
* **Baseline**: POD of the training fields (16 modes) with one Gaussian process per mode on the eight shape and
  operating parameters. For the blades with a bump it gets the parameters of the nominal shape underneath, which is
  all it would have in practice.

## Results

![errors of the three models](results/figures/errors.png)

| relative L2 error of the Mach field | POD-GP | neural operator |
|---|---|---|
| test blades of the family | 5.8 % | **2.5 %** |
| blades with a local bump | 5.4 % | **2.9 %** |

| mean error of the Mach number within 2 mm of the wall | POD-GP | neural operator |
|---|---|---|
| test blades of the family | 0.060 | **0.016** |
| blades with a local bump | 0.052 | **0.019** |

* The operator is about twice as accurate as the POD-GP over the whole passage and three to four times as accurate
  near the wall, where the POD-GP smears the boundary layer and the trailing-edge wake.
* It reads the bumps from the geometry and keeps most of its accuracy outside the family (2.5 % → 2.9 %).
* It does **not** reproduce the strongest effect of a bump: on the rear suction side, where the flow is close to sonic,
  a bump creates a small supersonic pocket closed by a shock (turboai-damage), and neither model predicts it (lower
  row of the first figure). The three blades with the largest errors are of that kind. 16 bump cases in a data set of
  128 family blades are not enough to learn it; training data with bumps would be the next step.
* The MeshGraphNet of turboai-shape-ml (10 % and 12 %) is shown for reference only: its errors were computed on the
  CFD mesh, including the far field and the wake region outside this grid, so the numbers are not directly comparable.

## Quick start

```bash
pip install -e .        # plus the turboai core package, PyTorch and nvidia-physicsnemo
bash scripts/run.sh python -m turboai_operator.grid                  # CFD fields -> regular grid (about 4 min)
bash scripts/run.sh python -m turboai_operator.train --epochs 500    # train and evaluate (about 50 min on CPU)
bash scripts/run.sh python -m turboai_operator.train --evaluate-only # evaluate the published model
bash scripts/run.sh python -m turboai_operator.baseline              # POD-GP baseline
bash scripts/run.sh python -m turboai_operator.figures
```

The grid step reads the OpenFOAM solutions of the TurboAI shape campaign (`$TURBOAI_RUNS/datasets/geo_v1`), which are
not in the repository; the trained model (`results/fno.pt`), the metrics and the predictions used in the figures are.

## Repository layout

```
turboai-neural-operator/
├── turboai_operator/
│   ├── grid.py        CFD solutions -> periodic grid; signed distance and mask from the blade outline
│   ├── train.py       PhysicsNeMo FNO: training, evaluation, error metrics
│   ├── baseline.py    POD-GP on the same grid
│   └── figures.py     field comparison and error summary
├── results/           trained model, metrics, predictions, figures
├── scripts/run.sh     runs a command with OpenFOAM and the Python environment loaded
└── tests/
```

<!-- footer:start -->
## The series

| # | Project | Question |
|:-:|---|---|
| 1 | [TurboAI](https://github.com/ignaciofuertecarrasco/TurboAI) | OpenFOAM CFD of a transonic vane, checked against the wind tunnel, with a Python API |
| 2 | [openfoam-viscous-work](https://github.com/ignaciofuertecarrasco/openfoam-viscous-work) | Viscous heating in the rhoSimpleFoam energy equation, added as an fvOption |
| 3 | [turboai-surrogates](https://github.com/ignaciofuertecarrasco/turboai-surrogates) | How few CFD runs does a millisecond surrogate need? |
| 4 | [turboai-shape-ml](https://github.com/ignaciofuertecarrasco/turboai-shape-ml) | Gaussian processes or a graph network over blade shape? Design checked by CFD |
| 5 | [turboai-damage](https://github.com/ignaciofuertecarrasco/turboai-damage) | Where does a 0.4 mm defect hurt, and can a model tell without CFD? |
| 6 | [turboai-agent](https://github.com/ignaciofuertecarrasco/turboai-agent) | The toolbox as typed tools for an LLM agent (MCP) |
| 7 | [vane-thermomech](https://github.com/ignaciofuertecarrasco/vane-thermomech) | CAD → mesh → thermal, static and modal FEA of the cooled vane, CAM, ML data set |
| 8 | [cax-components](https://github.com/ignaciofuertecarrasco/cax-components) | CFD, FEA and a differentiable surrogate as Tesseract components |
| 9 | [vane-incidence](https://github.com/ignaciofuertecarrasco/vane-incidence) | What ±20° of off-design incidence does to loss, heat transfer and metal temperature |
| 10 | **turboai-neural-operator** (this one) | Can a neural operator learn the whole flow field from the blade geometry alone? |
| 11 | [turboai-multifidelity](https://github.com/ignaciofuertecarrasco/turboai-multifidelity) | Many coarse-mesh runs and a few fine-mesh runs: how few fine runs are enough? |
| 12 | [turboai-agent-eval](https://github.com/ignaciofuertecarrasco/turboai-agent-eval) | How well do small local LLMs use simulation tools, and what does a harness add? |

Overview page: https://ignaciofuertecarrasco.github.io/cax-portfolio/

## License

MIT, see [LICENSE](LICENSE). The LS-89 geometry and measurements are from T. Arts et al., VKI TN-174 (1990).
<!-- footer:end -->
