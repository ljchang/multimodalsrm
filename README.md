# MultimodalSRM

[![CI](https://github.com/ljchang/multimodalsrm/actions/workflows/ci.yml/badge.svg)](https://github.com/ljchang/multimodalsrm/actions/workflows/ci.yml)
[![Documentation](https://img.shields.io/badge/docs-online-teal)](https://ljchang.github.io/multimodalsrm/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Shared response models for observations measured across people, modalities and native sampling times.

**Version `0.4.10`.** This package contains the extracted R-MSRM and GP-MSRM implementations. Software checks, fit convergence, uncertainty calibration and empirical recovery are separate claims.

## Models

- **R-MSRM (`MultimodalSRM`)** estimates one exact common latent response per run by default, with participant–modality mappings and regularized response kernels.
- **GP-MSRM (`BayesianMultimodalSRM`)** uses a continuous shared latent Gaussian process, individual observation mappings, explicit priors, MAP estimation and supported posterior workflows.

Both use named native-time observations, masks and missing streams. They preserve explicit information boundaries for held-out prediction. Learned FIR responses are deferred. Legacy neighborhood, graph, mixture and reference estimators are not exported by this package. See the [capability and backend matrix](docs/capabilities.md) before choosing a workflow.

Two functions estimate shared **response timing** in the frequency domain, each with a test of whether any timing relation is detectable: `estimate_responses` for R-MSRM, where the latent penalty then takes no part in the estimate, and `multimodalsrm.bayesian.whittle_estimate` for GP-MSRM, whose cost grows linearly with the number of samples. Both are validated on simulations only. See [how they work](docs/concepts.md#estimating-response-timing-in-the-frequency-domain) and the [examples](docs/tutorials.md#frequency-domain-response-estimation).

`Response(BatemanSCR(...))` models skin-conductance streams across R and supported GP workflows. See the [SCR guide](docs/scr-responses.md) and [shared R/GP example](examples/scr_quickstart.py). Version 0.2.0 removed `BachSCR`; reproduce Bach models and archives in a 0.1.0 environment ([migration](docs/migration.md#skin-conductance-responses)).

## Install

Python 3.12 or later is required. Install the release from PyPI:

```sh
python -m pip install "multimodalsrm==0.4.10"
# Optional Bayesian runtime:
python -m pip install "multimodalsrm[bayesian]==0.4.10"
```

Enable float64 before using the Bayesian model (`JAX_ENABLE_X64=true`). See the [installation guide](https://ljchang.github.io/multimodalsrm/getting-started/) for environment setup.

### Development and runnable examples

The example scripts live in the source repository. From a clone:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/r_quickstart.py
python examples/r_frequency_domain.py  # response timing from estimate_responses
```

For the optional Bayesian runtime:

```sh
python -m pip install -e '.[bayesian]'
JAX_ENABLE_X64=true JAX_PLATFORM_NAME=cpu python examples/gp_map_quickstart.py
JAX_ENABLE_X64=true JAX_PLATFORM_NAME=cpu python examples/gp_frequency_domain.py  # response timing from whittle_estimate
```

The base install does not require JAX, NumPyro, ArviZ or plotting libraries. The Bayesian extra pins the runtime used by the source handoff; enabling float64 is required. Editable source installs follow the checkout; use the `v0.2.0` tag to match this release.

## Data and imports

```python
from multimodalsrm import MultimodalSRM, TimeSeries, Identity, Gaussian, Response
from multimodalsrm.bayesian import BayesianMultimodalSRM, BayesianPriors

# values: (observations, features); times: (observations,).
# Each modality retains its own timestamps. A mask marks observed entries.
# data = {participant: {run: {modality: TimeSeries(values, times, mask)}}}
```

Use consistent timestamp units across streams. Separate runs have separate latent responses; participants viewing the same run share one response. `n_factors=K` chooses the latent dimensionality rather than estimating K. The [runnable tutorials](docs/tutorials.md) demonstrate fitting, explicit target exclusion, independent new runs and GP archive replay on small synthetic data.

## Documentation and development

- **[Read the documentation](https://ljchang.github.io/multimodalsrm/)** — installation, data preparation, model concepts, and tutorials.
- [Documentation overview](docs/index.md), [installation](docs/getting-started.md), and [model concepts](docs/concepts.md)
- [Tutorials](docs/tutorials.md) and [capabilities](docs/capabilities.md)
- [Preview and contribute to the Zensical site](docs/documentation.md)
- [Migration and archive compatibility](docs/migration.md)
- [Source integration and provenance](docs/model-integration.md)
- [CI and test policy](docs/testing.md)
- [Release setup](docs/releasing.md), [contributing](CONTRIBUTING.md) and [changelog](CHANGELOG.md)
- [Post-release Linux CPU/GPU evaluation plan](docs/superpowers/plans/2026-09-21-post-release-linux-performance-evaluation.md)
- [Prior Apple MPS feasibility findings](docs/performance/2026-09-19-apple-mps-feasibility.md)
- [Linux CUDA GPU opportunities for R, GP-MAP and GP posterior](docs/performance/2026-09-21-linux-cuda-gpu-opportunities.md)
- [Algorithmic GP speedups: grouped state-space, MAP and posterior reformulations](docs/performance/2026-09-21-gp-algorithmic-opportunities.md)
- [GP speedup experiments: MAP warm start, grouped state-space and blocked Gibbs](docs/performance/2026-09-21-gp-speedup-experiments.md)

Routine PR checks use documentation-only checks or Linux core regressions and Bayesian smoke tests, depending on the changed files. The full Linux/macOS suites and wheel/source-distribution checks run on request and before every release. See the [test policy](docs/testing.md) and current CI run for coverage and evidence. Passing CI does not certify scientific validity or authorize a new release.

## License and citation

MIT licensed; see [LICENSE](LICENSE). The implementation was extracted from Luke J. Chang's [shared-response-models](https://github.com/ljchang/shared-response-models) research repository with contributor provenance retained in the [integration record](docs/model-integration.md). Citation metadata is in [CITATION.cff](CITATION.cff). No package DOI or associated publication is claimed. Research observations and fitted archives are not distributed.
