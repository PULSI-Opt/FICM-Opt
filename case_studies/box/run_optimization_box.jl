"""
Box-case-study optimization for the CSTR-CM and PFR-CM model.

Inputs are the model/configuration selectors below and the corresponding
configuration-specific NPZ, HDF5, and (for CSTR) JSON data files in the
working directory. The script builds and solves a time-dependent
InfiniteOpt model on the selected CPU or GPU backend, prints the optimized
boundary heat-removal values and timing, and writes the temperature solution
to a model- and backend-specific JSON file.

list of files to provide (if saved by using an FICM config file "CONFIG"):
if using CSTR-CM:
- cstr_inletmap_CONFIG.npy
- cstr_outletmap_CONFIG.npy
- cstr_core_CONFIG.h5
- QdivV_for_InletCSTRs_CONFIG.json
- cstr_bc_CONFIG.npy for each boundary 'bc'
if using PFR-CM:
- pfr_inletmap_CONFIG.npy
- pfr_core_CONFIG.h5
- pfr_bc_CONFIG.npy for each boundary 'bc'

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

config = "CONFIG3"  # This is the config file OpenCCM used to develop the FICM and included in the saved files.
# change to "CONFIG1" if using PFR-CM

model = "cstr"      # change to "pfr" if using PFR-CM
CPU_flag = true     # change to "false" if running on GPU

Cond = 70;  # fluid conductivity
ρ = 700;    # fluid density
cp = 1000;  # fluid specific heat

# bounds for temperatures and heat removals
T_min = 273.15;
T_max = 400.0  ;
flux_min, flux_max = (-20, 0);

T_ic = 295.5;           # initial temperature in the system
T_sp = 20 + 273.15;     # setpoint temperature
T_inlet = 22 + 273.15;  # fluid inlet temperature

tf = 400;               # final time
tspan = [0, tf];
num_supports_t = 200;   # number of discretization points in the time domain
num_supports_V = 3;     # number of discretization points in the PFR volume domain (will not affect the code if using CSTR-CM)

println(" ====== Box Case Study Optimization ====== ")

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
    RHS_domainInlet_BC = zeros(num_cstrs);
    RHS_domainInlet_BC[InletCSTRs] += bcQdivV;

    boundaries = ["westWall","eastWall","frontWall","backWall","floor","ceiling"];
    num_boundaries = length(boundaries);
    boundaryCSTRs = Dict();

    for bc in boundaries
        boundaryCSTRs[bc] = npzread("./" * model * "_" * bc * "_" * config * ".npy") .+ 1 ;
    end

    """
        HT_flags_gen(num_cstrs, boundaries, boundaryCSTRs)

    Construct a compartment-by-boundary indicator matrix 
    to flag compartments including terms from the domain's heat transfer boundary conditions.
    """
    function HT_flags_gen(num_cstrs, boundaries, boundaryCSTRs)
        num_boundaries = length(boundaries);
        HTflags = zeros(num_cstrs, num_boundaries);
        for ind in 1:num_cstrs
            for bc in 1:num_boundaries
                if ind in boundaryCSTRs[boundaries[bc]]
                    HTflags[ind,bc] = 1;
                end
            end
        end
        return HTflags
    end

    HTflags = HT_flags_gen(num_cstrs, boundaries, boundaryCSTRs);
    Areas = [2.6*3, 2.6*3, 2.4*2.6, 2.4*2.6, 2.4*3, 2.4*3];           # another format: Dict("westWall" =>2.6*3,"eastWall" =>2.6*3,"frontWall" =>2.4*2.6,"backWall" =>2.4*2.6,"floor" =>2.4*3,"ceiling" =>2.4*3)
    num_BounCSTRs = zeros(num_boundaries);
    for j in 1:num_boundaries
        num_BounCSTRs[j] = length(boundaryCSTRs[boundaries[j]]);
    end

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
    end

    # Backward finite differences approximate time derivatives at the selected supports.
    @infinite_parameter(inf_model, t ∈ [tspan[1], tspan[2]], num_supports = num_supports_t, derivative_method= FiniteDifference(Backward()) );

    @variable(inf_model, T_min ≤ T[i=1:num_cstrs] ≤ T_max, Infinite(t));
    @variable(inf_model, flux_min ≤ qw[i=1:num_boundaries] ≤ flux_max);

    # Distribute each wall's heat-removal rate across its boundary compartments,
    # then scale the contribution by the fluid properties and volume terms.
    @expression(inf_model, RHS_HT_term[i=1:num_cstrs], sum(HTflags[i,:] .* (qw .* Areas ./ num_BounCSTRs) .* (Cond /ρ /cp /volumes[i])) )

    # B.C.
    # Each compartment's balance combines compartments inter-connection exchanges, domain inlet flow,
    # and boundary heat transfer.
    @constraint(inf_model, ODEs[i=1:num_cstrs], ∂(T[i],t) == (T' * QdivV)[i] + RHS_domainInlet_BC[i] * T_inlet + RHS_HT_term[i]);

    # I.C.
    # Initialize every compartment at the same specified temperature.
    @constraint(inf_model, IC[i=1:num_cstrs], T[i](0) == T_ic);

    # ======================================================================
    #  Objective Function & Optimizing 
    # ======================================================================
    # Minimize the volume- and time-normalized squared deviation from the setpoint.

    domainVol = sum(volumes);

    @objective(inf_model, Min, (∫( @force_nonlinear(sum( volumes[i]*(T[i] - T_sp)^2 for i=1:num_cstrs)) , t))/domainVol/tf  );

    t0 = Base.time_ns();
    CUDA.@allowscalar build_transformation_backend!(inf_model, print_build_info = true)
    t1 = Base.time_ns();
    optimize!(inf_model, print_build_info = true)
    t2 = Base.time_ns();
    println("Build: ", (t1 - t0) / 1e9, " s | Optimize: ", (t2 - t1) / 1e9, " s")
    println("Case Study: box  | model: cstr |  qw:")
    println(CUDA.@allowscalar value.(qw))

    T_array = Array{Float64}(undef, num_cstrs, num_supports_t);
    for i in 1:num_cstrs
        T_array[i, :] = collect(CUDA.@allowscalar value.(T[i]))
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
    else
        open("cstr_opt_GPU_$(num_cstrs)cstrs_$(num_supports_t)tsupports_$(tf)tf_$(config)_Temp.json", "w") do f
            JSON3.write(f, T_array)
        end
    end

elseif model == "pfr"

    #  ========= Load PFR-CM Data ==================
    # Load PFR-CM inlet, flow, volume, and connection data.
    InletPFRs = npzread("pfr_inletmap_"* config *".npy")[:,1] .+1;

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

    boundaries = ["westWall","eastWall","frontWall","backWall","floor","ceiling"];
    num_boundaries = length(boundaries);
    boundaryPFRs = Dict();

    for bc in boundaries
        boundaryPFRs[bc] = npzread("./" * model * "_"  * bc * "_" * config * ".npy")  .+ 1;
    end

    """
        HT_flags_gen(num_pfrs, boundaries, boundaryPFRs)

    Construct a PFR-by-boundary indicator matrix to flag PFRs including
    terms related to the domain boundary heat transfer conditions.
    """
    function HT_flags_gen(num_pfrs, boundaries, boundaryPFRs)
        num_boundaries = length(boundaries);
        HTflags = zeros(num_pfrs, num_boundaries);
        for ind in 1:num_pfrs
            for bc in 1:num_boundaries
                if ind in boundaryPFRs[boundaries[bc]]
                    HTflags[ind,bc] = 1;
                end
            end
        end
        return HTflags
    end

    HTflags = HT_flags_gen(num_pfrs, boundaries, boundaryPFRs);

    Areas = [2.6*3, 2.6*3, 2.4*2.6, 2.4*2.6, 2.4*3, 2.4*3];                                 # Dict("westWall" =>2.6*3,"eastWall" =>2.6*3,"frontWall" =>2.4*2.6,"backWall" =>2.4*2.6,"floor" =>2.4*3,"ceiling" =>2.4*3)
    num_BounPFRs = zeros(num_boundaries);
    for j in 1:num_boundaries
        num_BounPFRs[j] = length(boundaryPFRs[boundaries[j]]);
    end

    # ======================================================================
    #  Infinite Model 
    # ======================================================================
    # Define the infinite-dimensional model and choose its solver backend.

    println("----- Setting Up the Model -----")

    if CPU_flag
        println("----- Using NLPModelsIpopt (CPU) -----")
        inf_model = InfiniteModel(ExaTranscriptionBackend(NLPModelsIpopt.IpoptSolver))
        set_time_limit_sec(inf_model, 12*3600)     
    else
        println("----- Using MadNLP (GPU) -----")
        inf_model = InfiniteModel(ExaTranscriptionBackend(MadNLPSolver, backend = CUDABackend()))
        set_optimizer_attribute(inf_model, "tol", 1e-8)
    end

    # Backward finite differences approximate derivatives on both model domains.
    @infinite_parameter(inf_model, t ∈ [tspan[1], tspan[2]], num_supports = num_supports_t, derivative_method= FiniteDifference(Backward()) );
    @infinite_parameter(inf_model, V ∈ [0.0, 1.0], num_supports = num_supports_V, derivative_method= FiniteDifference(Backward()));

    @variable(inf_model, T_min ≤ T[i=1:num_pfrs] ≤ T_max, Infinite(t,V));

    @variable(inf_model, flux_min ≤ qw[i=1:num_boundaries] ≤ flux_max);

    # Distribute each boundary's heat-removal rate across its boundary PFRs,
    # then scale the contribution by the fluid properties and volume terms.
    @expression(inf_model, RHS_HT_term[i=1:num_pfrs], sum(HTflags[i,:] .* (qw .* Areas ./ num_BounPFRs) .* (Cond /ρ /cp /volumes[i])) );

    # The first term represents axial advection; the second adds boundary heat transfer.
    @constraint(inf_model, PDEs[i=1:num_pfrs], ∂(T[i],t) == - Q_pfrs[i] * ∂(T[i],V) / volumes[i] + RHS_HT_term[i]); 

    # Couple each PFR inlet to the weighted outlet derivatives of connected upstream PFRs.
    @constraint(inf_model, Inlets[i=1:num_pfrs], ∂(T[i],t)(t,0) == sum( E[(ups,tar)] * ∂(T[ups],t)(t,1.0) for (ups,tar) in keys(E) if tar == i));

    # Apply the initial temperature throughout the domain, except at the domain inlet points,
    # which use the specified inlet temperature.

    innerPFRs = setdiff(1:num_pfrs, InletPFRs);
    restrict_nonzero_v(v_s) = 0 < v_s;
    @constraint(inf_model, IC_inlets_nz[i=InletPFRs], T[i](0,V) == T_ic, DomainRestriction(restrict_nonzero_v,V));
    @constraint(inf_model, IC_inlets[i=InletPFRs], T[i](0,0) == T_inlet);
    @constraint(inf_model, IC_inner[i=innerPFRs], T[i](0,V) == T_ic);

    # ======================================================================
    #  Objective Function & Optimizing 
    # ======================================================================
    # Minimize the setpoint deviation integrated over time and the normalized PFR coordinate.
    
    domainVol = sum(volumes);
    @objective(inf_model, Min, (∫(∫( @force_nonlinear(sum((T[i] - T_sp)^2 for i=1:num_pfrs)) , t) , V))/domainVol/tf  );

    t0 = Base.time_ns();
    CUDA.@allowscalar build_transformation_backend!(inf_model, print_build_info = true)
    t1 = Base.time_ns();
    optimize!(inf_model, print_build_info = true)
    t2 = Base.time_ns();
    println("Build: ", (t1 - t0) / 1e9, " s | Optimize: ", (t2 - t1) / 1e9, " s")
    println("Case Study: box  | model: pfr  | qw:")
    println(CUDA.@allowscalar value.(qw))


    # Collect the optimized temperature field at each temporal and spatial support point.

    T_array = Array{Float64}(undef, num_pfrs, num_supports_t, num_supports_V);
    for i in 1:num_pfrs
        T_array[i, :, :] = collect(CUDA.@allowscalar value.(T[i]))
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
    else
        open("pfr_opt_GPU_$(num_pfrs)pfrs_$(num_supports_t)tsupports_$(num_supports_V)vsupports_$(tf)tf_$(config)_Temp.json", "w") do f
            JSON3.write(f, T_array)
        end
    end
end
