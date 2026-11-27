# FICM-Opt

This repository contains the source code associated with our paper on optimization 
of flow systems with an embedded flow-informed compartmental model (FICM).


## Repository Structure

- `src/`: Model Development -- develop an FICM and save the compartment network
- `case_studies/`: Optimization scripts -- embed the saved compartment network into an optimization problem and solve
- `postprocessing/`: script to map the optimal compartmental solution back onto the system's continuous domain

## Requirements

- InfiniteOpt.jl v0.6.4
- InfiniteExaModels.jl v0.1.4
- NLPModelsIpopt.jl v0.11.3
- MadNLPGPU.jl v0.10.3 (optional - if running the optimization on GPU)
- CUDA v6.4.2 (optional - if running the optimization on GPU)
- CUDSS v0.8.1 (optional - if running the optimization on GPU)
- OpenCCM v1.0.0.
- NPZ v0.4.3
- JSON3 v1.14.4
- HDF5 v0.17.4


## Citation

Please cite the associated paper if you use this code.
