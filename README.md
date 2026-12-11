# FICM-Opt

This repository contains the source code associated with our paper on optimization 
of flow systems with an embedded flow-informed compartmental model (FICM).


## Repository Structure

- `src/`: Model Development -- develop an FICM and save the compartment network
- `case_studies/`: Optimization scripts -- embed the saved compartment network into an optimization problem and solve
- `postprocessing/`: script to map the optimal compartmental solution back onto the system's continuous domain

## Requirements

### Software
- Julia: v"1.12.5" (for optimization)
- Python: v"3.13.0" (for FICM development and solution mapping)
- OpenFOAM: v2512 (for obtaining steady-state flow field)
- OpenCCM: v"1.0.0" (used to set up compartmentalization and solution mapping codes provided here)

Note that OpenCCM was installed from source using an updated revision of the code that has not yet been formally released. Although the package reports version 1.0, the version available on PyPI does not include these updates.

### Julia Packages Used
- InfiniteOpt v0.6.4
- InfiniteExaModels v0.1.4
- NLPModelsIpopt v0.11.3
- MadNLPGPU v0.10.3 (optional - if running the optimization on GPU)
- CUDA v6.4.2 (optional - if running the optimization on GPU)
- CUDSS v0.8.1 (optional - if running the optimization on GPU)
- NPZ v0.4.3
- JSON3 v1.14.4
- HDF5 v0.17.4


## Citation

Please cite the associated paper if you use this code.
