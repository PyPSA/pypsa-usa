[![DOI](https://zenodo.org/badge/500892486.svg)](https://zenodo.org/doi/10.5281/zenodo.10815964)
[![Documentation Status](https://readthedocs.org/projects/pypsa-usa/badge/?version=latest)](https://pypsa-usa.readthedocs.io/en/latest/?badge=latest)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

# PyPSA-USA: An Open-Source Energy System Optimization Model for the United States

## See our [readthedocs](https://pypsa-usa.readthedocs.io/en/latest/) for installation and usage instructions.

PyPSA-USA is an open-source power systems model of the bulk transmission systems in the United
States. This workflow draws from the work of
[pypsa-eur](https://pypsa-eur.readthedocs.io/en/latest/index.html) to build a highly
configurable power systems model that can be used for capacity expansion modeling, production
cost simulation, and power flow analysis. It can optionally be extended with sector coupling —
adding the natural gas network and residential, commercial, industrial, and transportation
demands — for full energy system studies.

![pypsa-usa Base Network](https://github.com/PyPSA/pypsa-usa/blob/0fe788397238b14f07857a9748aa86c7781bfa27/docs/source/_static/PyPSA-USA_network.png)

# Quickstart

With [uv](https://docs.astral.sh/uv/) installed:

```bash
git clone https://github.com/PyPSA/pypsa-usa.git
cd pypsa-usa
bash init_pypsa_usa.sh   # seed the per-user config files into workflow/config
cd workflow
uv run snakemake -j1 --configfile config/config.default.yaml
```

See the [documentation](https://pypsa-usa.readthedocs.io/en/latest/) for full installation
instructions (environment setup, solver, EIA API key) and usage details.

# Contributing

We welcome your contributions to this project. Please see the [contributions](https://pypsa-usa.readthedocs.io/en/latest/contributing.html) guide in our readthedocs page for more information. Please do not hesitate to reach out to Kamran Tehranchi (ktehranchi@stanford.edu), Dr. Trevor Barnes (trevor_barnes@sfu.ca), or Professor Inês Azevedo (iazevedo@stanford.edu) with specific questions, requests, or feature ideas.

# License

The project is licensed under MIT License.

# Citation

If you use PyPSA-USA in your research, please cite our peer-reviewed publication in Environmental Research Letters:

> Tehranchi, K., Barnes, T., Frysztacki, M., & Azevedo, I. M. L. (2026). Costs and benefits of transmission investments in the United States under different policy scenarios. *Environmental Research Letters*, 21(19), 194039. https://doi.org/10.1088/1748-9326/aea586

The BibTeX entry is on the [Citing PyPSA-USA](https://pypsa-usa.readthedocs.io/en/latest/#citing-pypsa-usa) section of the docs, and the "Cite this repository" button on GitHub (from `CITATION.cff`) generates it too. Other publications using PyPSA-USA are on the [Publications](https://pypsa-usa.readthedocs.io/en/latest/publications.html) page.
