"""
Channel-case-study optimization of outlet A concentration using either the
CSTR-CM or PFR-CM model.

Inputs include the model and configuration selectors and the corresponding
configuration-specific NPZ and HDF5 files in the working directory; the CSTR
case also reads an inlet-boundary JSON file. Model parameters are set in this
script. It builds and solves a time-dependent InfiniteOpt model on the
selected CPU or GPU backend, prints the optimized inlet temperature and
build/optimization times, and writes the temperature and species-concentration
trajectories to model- and backend-specific JSON files.

list of files to provide (if saved by using an FICM config file "CONFIG"):
if using CSTR-CM:
- cstr_inletmap_CONFIG.npy
- cstr_outletmap_CONFIG.npy
- cstr_core_CONFIG.h5
- QdivV_for_InletCSTRs_CONFIG.json
- cstr_wall_CONFIG.npy
if using PFR-CM:
- pfr_inletmap_CONFIG.npy
- pfr_core_CONFIG.h5
- pfr_wall_CONFIG.npy

"""

# ==== imports ====
using HDF5
using JSON3
using NPZ
using InfiniteOpt
using InfiniteExaModels
using NLPModelsIpopt
using CUDA, MadNLPGPU, CUDSS


# ==== User-specified variables ====

config = "CONFIG"   # This is the config file OpenCCM used to develop the FICM and included in the saved files.
model = "cstr"      # change to "pfr" if using PFR-CM
CPU_flag = true     # change to false if running on GPU
num_species = 2;    # number of species in the system, here 1:A and 2:B

cond = 16.67;   # fluid conductivity
rhocp = 4e6;    # fluid density multiplied by its specific heat

# bounds for temperatures in the system and for manipulated variable: fluid inlet temperature
T_min = 25 + 273.15;
T_max = 65 + 273.15;
T_in_min, T_in_max = (45, 65) .+ 273.15;;

# bounds for concentrations in the system
c_min = 0.0;
c_max = 5.0;

T_ic = 303;             # initial temperature in the system
c_ic = 0.0;             # initial concentration in the system (for both A and B)

rxn_coef_frwd = [-2, 2];               # rA = 10.0*exp(-3000.0/T)*cB -2.0*exp(-2000.0/T)*cA
rxn_coef_bkwd = [10, -10]; 
Ef = 2000.0;
Er = 3000.0;
H_rxn = 8.314e6;                       # heat of reaction; will be absorbed by the fluid; [J/kmol]
rxn_heat = H_rxn/rhocp;

qw = -10;                              # [K/m] heat removal at walls
cA_inlet = 5.0;                        # [kmol/m3] concentraiton of A at the domain inlet 

tf = 400;               # final time
tspan = [0, tf];
num_supports_t = 400;   # number of discretization points in the time domain
num_supports_V = 3;     # number of discretization points in the PFR volume domain (will not affect the code if using CSTR-CM)


println(" ====== Channel Case Study Optimization ====== ")

if model == "cstr"

    #  ========= Load CSTR-CM Data ==================
    # Load CSTR-CM connectivity, flow, volume, and inlet-boundary data.
    
    InletCSTRs = npzread("cstr_inletmap_"*config*".npy")[:,1] .+ 1;     # +1 because indexing in julia starts at one, unlike python that starts with zero
    OutletCSTRs = npzread("cstr_outletmap_"*config*".npy")[:,1] .+ 1;

    QdivV, volumes = h5open("cstr_core_"*config*".h5", "r") do f
        read(f, "QdivV"),
        read(f, "volumes")
    end
    # HDF5.jl reads in column-major order; Python/h5py writes row-major.
    QdivV                       = collect(QdivV')
    num_cstrs = length(volumes)

    bcQdivV = collect(JSON3.parsefile("QdivV_for_InletCSTRs_"*config*".json"));

    # Assemble the inlet contribution to each compartment's temperature balance.
    HT_RHS_domainInlet_BC = zeros(num_cstrs);
    HT_RHS_domainInlet_BC[InletCSTRs] = bcQdivV;
    # Simialr term for species mass balances.
    MT_RHS_domainInlet_BC = zeros(num_species, num_cstrs);
    MT_RHS_domainInlet_BC[1,InletCSTRs] = bcQdivV; # only A at the inlet

    boundaryCSTRs = npzread("./" * model * "_" * "wall_" * config * ".npy") .+ 1 ;
    
    """
        HT_flags_gen(num_cstrs, boundaries, boundaryCSTRs)

    Construct an indicator vector 
    to flag compartments that include terms from the domain's heat transfer boundary conditions.
    """
    function HT_flags_gen(num_cstrs, boundaryCSTRs)
        HTflags = zeros(num_cstrs);
        for ind in 1:num_cstrs
            if ind in boundaryCSTRs
                HTflags[ind] = 1;
            end
        end
        return HTflags
    end

    HTflags = HT_flags_gen(num_cstrs, boundaryCSTRs);
    L=8; Lc=2;                                      # L= length of the pipe ||| Lc= length of the recir region (equals to diameter of that circle)
    Area = L+ (L - Lc + π*Lc/2);                    # "wall" area assuming 1 meter depth -- 2D equivalent of a 3D problem
    num_WallCSTRs = length(boundaryCSTRs);
    factor = Area / num_WallCSTRs * cond /rhocp ;   # helper variable

    # ======================================================================
    #  Infinite Model 
    # ======================================================================
    # Define the infinite-dimensional model and choose its solver backend.

    println("----- Setting Up the Model -----")

    if CPU_flag
        println("----- Using NLPModelsIpopt (CPU) -----")
        inf_model = InfiniteModel(ExaTranscriptionBackend(NLPModelsIpopt.IpoptSolver))
    else
        println("----- Using MadNLP (GPU) -----")
        inf_model = InfiniteModel(ExaTranscriptionBackend(MadNLPSolver, backend = CUDABackend()))
        set_optimizer_attribute(inf_model, "tol", 1e-8)
        set_optimizer_attribute(inf_model, "acceptable_tol", 1e-8);
    end

    # Backward finite differences approximate time derivatives at the selected supports.
    @infinite_parameter(inf_model, t ∈ [tspan[1], tspan[2]], num_supports = num_supports_t, derivative_method= FiniteDifference(Backward()) );

    @variable(inf_model, T_min ≤ T[i=1:num_cstrs] ≤ T_max, Infinite(t));
    @variable(inf_model, c_min ≤ c[i=1:num_species, j=1:num_cstrs] ≤ c_max, Infinite(t)); #c[1]=cA c[2]=cB
    @variable(inf_model, T_in_min ≤ T_inlet ≤ T_in_max);

    # B.C.
    # Each compartment's balance combines compartments inter-connection exchanges, domain inlet flow,
    # boundary heat transfer, and reaction heat.
    @constraint(inf_model, HTODEs[i=1:num_cstrs], ∂(T[i],t) == (T' * QdivV)[i] + HT_RHS_domainInlet_BC[i] * T_inlet + HTflags[i] * qw * factor /volumes[i] + rxn_heat * ( rxn_coef_frwd[2] * exp(-Ef/T[i]) * c[1,i] +  rxn_coef_bkwd[2] * exp(-Er/T[i]) * c[2,i]) );
    @constraint(inf_model, MTODEs[i=1:num_species, j=1:num_cstrs], ∂(c[i,j],t) == (c * QdivV)[i,j] + MT_RHS_domainInlet_BC[i,j] * cA_inlet +  rxn_coef_frwd[i] * exp(-Ef/T[j]) * c[1,j] +  rxn_coef_bkwd[i] * exp(-Er/T[j]) * c[2,j]);

    # I.C.
    # Initialize every compartment at the same specified temperature and concentraiton.
    @constraint(inf_model, HTIC[i=1:num_cstrs], T[i](0) == T_ic);
    @constraint(inf_model, MTIC[i=1:num_species, j=1:num_cstrs], c[i,j](0) == c_ic);

    # ======================================================================
    #  Objective Function & Optimizing 
    # ======================================================================
    # Minimize the volume- and time-normalized squared deviation from the setpoint.

    Qout = sum(-QdivV[i,i] for i=OutletCSTRs);
    @expression(inf_model, cA_out, sum(collect(c[1,i](tspan[2]) * (-QdivV[i,i]) for i=OutletCSTRs))/Qout)

    @objective(inf_model, Min, cA_out)

    t0 = Base.time_ns();
    CUDA.@allowscalar build_transformation_backend!(inf_model, print_build_info = true)
    t1 = Base.time_ns();
    optimize!(inf_model, print_build_info = true)
    t2 = Base.time_ns();
    println("Build: ", (t1 - t0) / 1e9, " s | Optimize: ", (t2 - t1) / 1e9, " s")
    println("Case Study: channel  | model: cstr |  T_inlet:")
    println(CUDA.@allowscalar value(T_inlet))

    T_array = Array{Float64}(undef, num_cstrs, num_supports_t);
    for i in 1:num_cstrs
        T_array[i, :] = collect(CUDA.@allowscalar value(T[i]))
    end

    cA_array = Array{Float64}(undef, num_cstrs, num_supports_t);
    for i in 1:num_cstrs
        cA_array[i, :] = collect(CUDA.@allowscalar value(c[1,i]))
    end

    cB_array = Array{Float64}(undef, num_cstrs, num_supports_t);
    for i in 1:num_cstrs
        cB_array[i, :] = collect(CUDA.@allowscalar value(c[2,i]))
    end

    # ======================================================================
    #  Saving optimal solution 
    # ======================================================================
    # Save the temperature trajectory; the filename records the solver backend
    # and discretization settings used for this run.

    if CPU_flag
        open("cstr_opt_CPU_$(num_cstrs)cstrs_$(num_supports_t)tsupports_$(tf)tf_$(config)_Temp.json", "w") do f
            JSON3.write(f, T_array)
        end

        open("cstr_opt_CPU_$(num_cstrs)cstrs_$(num_supports_t)tsupports_$(tf)tf_$(config)_cA.json", "w") do f
            JSON3.write(f, cA_array)
        end

        open("cstr_opt_CPU_$(num_cstrs)cstrs_$(num_supports_t)tsupports_$(tf)tf_$(config)_cB.json", "w") do f
            JSON3.write(f, cB_array)
        end
    else
        open("cstr_opt_GPU_$(num_cstrs)cstrs_$(num_supports_t)tsupports_$(tf)tf_$(config)_Temp.json", "w") do f
            JSON3.write(f, T_array)
        end

        open("cstr_opt_GPU_$(num_cstrs)cstrs_$(num_supports_t)tsupports_$(tf)tf_$(config)_cA.json", "w") do f
            JSON3.write(f, cA_array)
        end

        open("cstr_opt_GPU_$(num_cstrs)cstrs_$(num_supports_t)tsupports_$(tf)tf_$(config)_cB.json", "w") do f
            JSON3.write(f, cB_array)
        end
    end

elseif model == "pfr"
    
    #  ========= Load PFR-CM Data ==================
    # Load PFR-CM inlet, flow, volume, and connection data.
    InletPFRs = npzread("pfr_inletmap_"* config *".npy")[:,1] .+1;
    OutletPFRs = npzread("pfr_outletmap_"* config *".npy")[:,1] .+1;

    Q_weight, volumes, Q_pfrs, connected_to_another_inlet = h5open("pfr_core_" * config * ".h5", "r") do f
            read(f, "Q_weight"),
            read(f, "volumes"),
            read(f, "Q_pfrs"),
            read(f, "connected_to_another_inlet")
        end
    connected_to_another_inlet  = collect(connected_to_another_inlet')   # now shape (N,3) like Python
    connected_to_another_inlet[:, 1] .+= 1   # inlet_node
    connected_to_another_inlet[:, 2] .+= 1   # connection ID but used to index Q_weight (also 0-based)
    connected_to_another_inlet[:, 3] .+= 1   # outlet_node
    
    num_pfrs = length(volumes);

    # Aggregate volume-weighted flows by upstream/downstream PFR pair for each PFR inlet boundary constraint.
    println("----- Pre-processing Qs -----")
    """
        preproc()

    Build a dictionary of volume-weighted flows keyed by upstream and target PFR indices,
    using the loaded connection table and flow-weight vector.
    """
    function preproc()
        E = Dict{Tuple{Int,Int}, Float64}()
        PFR_target, PFR_ups = 0, 0;
        size_ctai = size(connected_to_another_inlet,1);
        for idx in 1:size_ctai
            temp = connected_to_another_inlet[idx,:];
            if (Int((temp[1]+1)/2), Int(temp[3]/2)) == (PFR_target, PFR_ups)
                PFR_ups = Int(temp[3]/2);                        # the PFR upstream of PFR_target & there is flow coming from it to PFR_target
                PFR_target = Int((temp[1]+1)/2);                 # the PFR for which c_inlet is being calculated
                E[(PFR_ups, PFR_target)] += Q_weight[temp[2]];    # the flow going from PFR_ups to PFR_target
            else
                PFR_ups = Int(temp[3]/2);                        # the PFR upstream of PFR_target & there is flow coming from it to PFR_target
                PFR_target = Int((temp[1]+1)/2);                 # the PFR for which c_inlet is being calculated
                E[(PFR_ups, PFR_target)] = Q_weight[temp[2]];    # the flow going from PFR_ups to PFR_target
            end
        end
        return E
    end

    E = preproc();

    boundaryPFRs = npzread("./" * model * "_" * "wall_" * config * ".npy") .+ 1 ;
    
    """
        HT_flags_gen(num_pfrs, boundaries, boundaryPFRs)

    Construct an indicator vector 
    to flag compartments that include terms from the domain's heat transfer boundary conditions.
    """
    function HT_flags_gen(num_pfrs, boundaryPFRs)
        HTflags = zeros(num_pfrs);
        for ind in 1:num_pfrs
            if ind in boundaryPFRs
                HTflags[ind] = 1;
            end
        end
        return HTflags
    end

    HTflags = HT_flags_gen(num_pfrs, boundaryPFRs);
    L=8; Lc=2;                                      # L= length of the pipe ||| Lc= length of the recir region (equals to diameter of that circle)
    Area = L+ (L - Lc + π*Lc/2);                    # "wall" area assuming 1 meter depth -- 2D equivalent of a 3D problem
    num_WallPFRs = length(boundaryPFRs);
    factor = Area / num_WallPFRs * cond /rhocp ;   # helper variable

    # ======================================================================
    #  Infinite Model 
    # ======================================================================
    # Define the infinite-dimensional model and choose its solver backend.

    println("----- Setting Up the Model -----")

    if CPU_flag
        println("----- Using NLPModelsIpopt (CPU) -----")
        inf_model = InfiniteModel(ExaTranscriptionBackend(NLPModelsIpopt.IpoptSolver))
        set_time_limit_sec(inf_model, 15*3600)     
    else
        println("----- Using MadNLP (GPU) -----")
        inf_model = InfiniteModel(ExaTranscriptionBackend(MadNLPSolver, backend = CUDABackend()))
        set_optimizer_attribute(inf_model, "tol", 1e-8);
        set_optimizer_attribute(inf_model, "acceptable_tol", 1e-8);
    end

    # Backward finite differences approximate derivatives on both model domains.
    @infinite_parameter(inf_model, t ∈ [tspan[1], tspan[2]], num_supports = num_supports_t, derivative_method= FiniteDifference(Backward()) );
    @infinite_parameter(inf_model, V ∈ [0.0, 1.0], num_supports = num_supports_V, derivative_method= FiniteDifference(Backward()));

    @variable(inf_model, T_min ≤ T[i=1:num_pfrs] ≤ T_max, Infinite(t,V));
    @variable(inf_model, c_min ≤ c[i=1:num_species, j=1:num_pfrs] ≤ c_max, Infinite(t,V))
    @variable(inf_model, T_in_min ≤ T_inlet ≤ T_in_max);

    # The first term represents axial advection; the second adds boundary heat transfer; the third adds heat of reaction.
    #   For the second term: Distribute each boundary's heat-removal rate across its boundary PFRs,
    #       then scale the contribution by the fluid properties and volume terms.
    @constraint(inf_model, HTPDEs[i=1:num_pfrs], ∂(T[i],t) == - Q_pfrs[i] * ∂(T[i],V) / volumes[i] + HTflags[i] * qw * factor /volumes[i] + rxn_heat * (rxn_coef_frwd[2] * exp(-Ef/T[i]) * c[1,i] +  rxn_coef_bkwd[2] * exp(-Er/T[i]) * c[2,i]) ) ; 
    # The first term represents axial advection; the second adds generation term due to reactions.
    @constraint(inf_model, MTPDEs[i=1:num_species, j=1:num_pfrs], ∂(c[i,j],t) == - Q_pfrs[j] * ∂(c[i,j],V) / volumes[j] + (rxn_coef_frwd[i] * exp(-Ef/T[j]) * c[1,j] +  rxn_coef_bkwd[i] * exp(-Er/T[j]) * c[2,j]) ) ; 

    # Couple each PFR inlet to the weighted outlet derivatives of connected upstream PFRs.
    @constraint(inf_model, HTInlets[i=1:num_pfrs], ∂(T[i],t)(t,0) == sum( E[(ups,tar)] * ∂(T[ups],t)(t,supports(V)[end]) for (ups,tar) in keys(E) if tar == i));
    @constraint(inf_model, MTInlets[i=1:num_species, j=1:num_pfrs], ∂(c[i,j],t)(t,0) == sum( E[(ups,tar)] * ∂(c[i,ups],t)(t,supports(V)[end]) for (ups,tar) in keys(E) if tar == j));

    # Apply the initial temperature throughout the domain, except at the domain inlet points,
    # which use the specified inlet temperature.
    innerPFRs = setdiff(1:num_pfrs, InletPFRs);
    restrict_nonzero_v(v_s) = 0 < v_s;
    @constraint(inf_model, HT_IC_inlets_nz[i=InletPFRs], T[i](0,V) == T_ic, DomainRestriction(restrict_nonzero_v,V));
    @constraint(inf_model, HT_IC_inlets[i=InletPFRs], T[i](0,0) == T_inlet);
    @constraint(inf_model, HT_IC_inner[i=innerPFRs], T[i](0,V) == T_ic);

    # Similar initial conditions for concentrations:
    function f_IC_MT(i,Vsupp)
        if i in InletPFRs
            if Vsupp == 0.0
                return cA_inlet
            else
                return c_ic
            end
        else
            return c_ic
        end
    end

    @parameter_function(inf_model, fICMT[i=1:num_pfrs] == (V) -> f_IC_MT(i, V));
    @constraint(inf_model, MT_IC_A[j=1:num_pfrs], c[1,j](0.0,V) == fICMT[j]);
    @constraint(inf_model, MT_IC_B[j=1:num_pfrs], c[2,j](0.0,V) == c_ic );

    # ======================================================================
    #  Objective Function & Optimizing 
    # ======================================================================
    # Minimize the setpoint deviation integrated over time and the normalized PFR coordinate.
    Qout = sum(Q_pfrs[i] for i=OutletPFRs);
    @expression(inf_model, cA_out, sum(collect(c[1,i](tspan[2],1.0) * Q_pfrs[i] for i=OutletPFRs))/Qout);
    @objective(inf_model, Min, cA_out)

    t0 = Base.time_ns();
    CUDA.@allowscalar build_transformation_backend!(inf_model, print_build_info = true)
    t1 = Base.time_ns();
    optimize!(inf_model, print_build_info = true)
    t2 = Base.time_ns();
    println("Build: ", (t1 - t0) / 1e9, " s | Optimize: ", (t2 - t1) / 1e9, " s")
    println("Case Study: channel  | model: pfr |  T_inlet:")
    println(CUDA.@allowscalar value(T_inlet))


    # Collect the optimized temperature field at each temporal and spatial support point.

    T_array = Array{Float64}(undef, num_pfrs, num_supports_t, num_supports_V);
    for i in 1:num_pfrs
        T_array[i, :, :] = collect(CUDA.@allowscalar value(T[i]))
    end

    cA_array = Array{Float64}(undef, num_pfrs, num_supports_t, num_supports_V);
    for i in 1:num_pfrs
        cA_array[i, :, :] = collect(CUDA.@allowscalar value(c[1,i]))
    end

    cB_array = Array{Float64}(undef, num_pfrs, num_supports_t, num_supports_V);
    for i in 1:num_pfrs
        cB_array[i, :, :] = collect(CUDA.@allowscalar value(c[2,i]))
    end

    # ======================================================================
    #  Saving optimal solution 
    # ======================================================================
    # Save the temperature field; the filename records the solver backend
    # and discretization settings used for this run.
    
    if CPU_flag
        open("pfr_opt_CPU_$(num_pfrs)pfrs_$(num_supports_t)tsupports_$(num_supports_V)vsupports_$(tf)tf_$(config)_Temp.json", "w") do f
            JSON3.write(f, T_array)
        end

        open("pfr_opt_CPU_$(num_pfrs)pfrs_$(num_supports_t)tsupports_$(num_supports_V)vsupports_$(tf)tf_$(config)_cA.json", "w") do f
            JSON3.write(f, cA_array)
        end

        open("pfr_opt_CPU_$(num_pfrs)pfrs_$(num_supports_t)tsupports_$(num_supports_V)vsupports_$(tf)tf_$(config)_cB.json", "w") do f
            JSON3.write(f, cB_array)
        end
    else
        open("pfr_opt_GPU_$(num_pfrs)pfrs_$(num_supports_t)tsupports_$(num_supports_V)vsupports_$(tf)tf_$(config)_Temp.json", "w") do f
            JSON3.write(f, T_array)
        end

        open("pfr_opt_GPU_$(num_pfrs)pfrs_$(num_supports_t)tsupports_$(num_supports_V)vsupports_$(tf)tf_$(config)_cA.json", "w") do f
            JSON3.write(f, cA_array)
        end

        open("pfr_opt_GPU_$(num_pfrs)pfrs_$(num_supports_t)tsupports_$(num_supports_V)vsupports_$(tf)tf_$(config)_cB.json", "w") do f
            JSON3.write(f, cB_array)
        end
    end
end
