% pypsa-usa documentation master file, created by
% sphinx-quickstart on Thu Aug 17 14:02:31 2023.
% You can adapt this file completely to your liking, but it should at least
% contain the root `toctree` directive.

# PyPSA-USA

PyPSA-USA is an open-source energy system dataset and modeling tool designed for expansion planning and operational simulations across the United States.

For a detailed description of the model, its methodology, and capabilities, please refer to our peer-reviewed publication in [Environmental Research Letters](https://doi.org/10.1088/1748-9326/aea586).

% update to be a url
![PyPSA-USA_Network](_static/PyPSA-USA_network.png)

## About

PyPSA-USA provides a versatile toolkit that allows you to customize both the **data** and **policy constraints** of your energy system planning model with ease. Through a straightforward configuration file, you can control the spatial, temporal, and operational resolution of your model, using access to cleaned and prepared historical and forecasted data. PyPSA-USA includes functionality to run both power sector studies and full energy system studies.

You can create and export a data model to use in your own homebrewed optimization model OR you can use the built-in PyPSA-USA optimization features to layer on additional policy and operational constraints. For planning studies, we've integrated data on regional Renewable Portfolio Standards (RPS), emissions constraints, and other state-level policy constraints. We're actively building this model so more features are on the way!

PyPSA-USA builds on and leverages the work of [PyPSA-EUR](https://pypsa-eur.readthedocs.io/en/latest/index.html) developed by TU Berlin. PyPSA-USA is actively developed by the [INES Research Group](https://ines.stanford.edu) at [Stanford University](https://www.stanford.edu/) and the [ΔE+ Research Group](https://www.sfu.ca/see/research/delta-e.html) at [Simon Fraser University](https://www.sfu.ca/).

```{note}
If you would like to discuss collaboration, model development, or using the model, please reach out to Kamran Tehranchi (**ktehranchi@stanford.edu**), Trevor Barnes (**trevor.barnes@ucl.ac.uk**), and Professor Inês Azevedo (**iazevedo@stanford.edu**).
```

## Citing PyPSA-USA

The recommended citation for research using PyPSA-USA is our peer-reviewed publication in [Environmental Research Letters](https://doi.org/10.1088/1748-9326/aea586):

> Tehranchi, K., Barnes, T., Frysztacki, M., & Azevedo, I. M. L. (2026). Costs and benefits of transmission investments in the United States under different policy scenarios. *Environmental Research Letters*, 21(19), 194039. [https://doi.org/10.1088/1748-9326/aea586](https://doi.org/10.1088/1748-9326/aea586)

```bibtex
@article{tehranchi_2026,
    doi = {10.1088/1748-9326/aea586},
    url = {https://iopscience.iop.org/article/10.1088/1748-9326/aea586},
    author = {Tehranchi, Kamran and Barnes, Trevor and Frysztacki, Martha and Azevedo, In{\^e}s M. L.},
    title = {Costs and benefits of transmission investments in the United States under different policy scenarios},
    year = {2026},
    volume = {21},
    number = {19},
    pages = {194039},
    journal = {Environmental Research Letters}
}
```

For additional publications using PyPSA-USA, see the [Publications](publications.md) page.

```{toctree}
:caption: 'Getting Started:'
:maxdepth: 1
:hidden:

about-introduction
about-install
about-usage
about-slurm
```

```{toctree}
:caption: 'Model Description:'
:maxdepth: 1
:hidden:

model-workflow
model-components
model-constraints
model-network-schema
```

```{toctree}
:caption: 'Model Data:'
:maxdepth: 1
:hidden:

data-transmission
data-demand
data-generators
data-lifetimes
data-costs
data-policies
data-sectors
data-naturalgas
data-hydrogen
data-services
data-industrial
data-transportation
```

```{toctree}
:caption: 'Model Configuration:'
:maxdepth: 1
:hidden:

config-spatial
config-configuration
config-wildcards
config-sectors
california-model
```

```{toctree}
:caption: 'Reference:'
:maxdepth: 1
:hidden:

release-notes
contributing
ai-use
publications
license
```
