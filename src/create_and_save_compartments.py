# ============================================================================
# Compartmentalization pipeline for the flow-informed compartment model (FICM)
#
# This script adapts the OpenCCM workflow to (i) construct a compartmental
# model from a CFD solution and (ii) export the reduced-order model
# information needed for optimization step such as compartments, 
# connectivity and boundary CSTRs/PFRs.
# ============================================================================

# ============== imports ==============
import h5py
import json

# Most of the core functionality comes from OpenCCM. The code below keeps the
# original workflow but adds custom export routines for the compartment model.
from typing import List, Tuple, Dict
from time import perf_counter_ns
import numpy as np
import matplotlib.pyplot as plt
from openccm.config_functions import ConfigParser
import pickle
from os.path import isfile
from openccm.compartment_models import create_model_network
from openccm.compartmentalize import calculate_compartments, create_compartment_network
from openccm.mesh import CMesh, convert_mesh, convert_velocities_to_flows, create_dof_to_element_map
from openccm.postprocessing import convert_to_vtu_and_save, create_element_label_gfu, create_compartment_label_gfu, label_compartments_openfoam, \
                            label_elements_openfoam, network_to_rtd, plot_results, visualize_model_network
from openccm.postprocessing.vtu_output import output_vector_openfoam, output_compartment_average_direction_vector
from openccm.io import load_velocity_and_direction_openfoam
from openccm.postprocessing.vtu_output import write_buffer_to_file_openfoam

# ============== configuration file ==============
# This is the config file OpenCCM accepts and needs. 
# Replace with the exact configuration used in your study. 
# You can have different config files to develop different 
# CSTR-CM or PFR-CM to compare. This config file name is included in all 
# files saved later in this script.
config = "CONFIG"

# ============== From OpenCCM run.py with some changes ==============
config_parser = ConfigParser(config)
config_parser.update_paths()

class CacheInfo:
    """
    Helper class to store caching related names and checks.
    Centralizes the on-disk cache names and the "already computed" checks used to
    avoid re-running expensive compartmentalization steps.
    """
    def __init__(self, config_parser: ConfigParser):
        model               = config_parser.get_item(['COMPARTMENT MODELLING',  'model'],               str)
        tmp_folder_path     = config_parser.get_item(['SETUP',                  'tmp_folder_path'],     str) 
        output_folder_path  = config_parser.get_item(['SETUP',                  'output_folder_path'],  str) 
        vtu_folder_path     = config_parser.get_item(['POST-PROCESSING',        'vtu_dir'],             str) 
        output_VTK          = config_parser.get_item(['POST-PROCESSING',        'output_VTK'],          bool)
        OpenCMP             = config_parser.get('INPUT', 'opencmp_sol_file_path', fallback=None) is not None

        self.name_cmesh                 = tmp_folder_path + 'cmesh.pickle'
        """Filename for saving the CMesh."""
        self.name_compartments_pre      = tmp_folder_path + model + '_' + 'compartments_pre.pickle'
        """Filename for saving the compartments before merging."""
        self.name_compartments_post     = tmp_folder_path + model + '_' + 'compartments_post.pickle'
        """Filename for saving the compartments after merging."""
        self.name_compartment_network   = tmp_folder_path + model + '_' + 'compartment_network.pickle'
        """Filename for saving the compartment network."""
        self.name_direction_sol         = tmp_folder_path + 'n_gfu.sol'
        """Filename for saving the director in OpenCMP format."""
        self.name_direction_vector      = tmp_folder_path + 'dir_vec.npy'
        """Filename for saving the director in numpy format."""
        self.name_model_info_opencmp     = output_folder_path + model + '_info'
        """Filename for saving the model info for visualziation."""
        self.name_model_network         = tmp_folder_path + model + '_network.pickle'
        """Filename for saving the PFR/CSTR network."""
        self.name_refined_mesh_opencmp  = tmp_folder_path + 'sim_fine.vol'
        """Filename for saving the refined OpenCMP mesh."""
        self.name_velocity_vector       = tmp_folder_path + 'vel_vec.npy'
        """Filename for saving the velocity vector in numpy format."""
        self.name_phase_fraction        = tmp_folder_path + 'phase_frac.npy'
        """Filename for saving the phase fraction data in numpy format."""
        self.name_flows_and_upwind      = tmp_folder_path + 'flows_and_upwind.npy'
        """Filename for saving the facet flows in numpy format."""

        if OpenCMP:
            name_velocity_info          = output_folder_path + 'velocity_info.vtu'
        else:  # OpenFOAM
            t0 = str(config_parser.get_list(['SIMULATION', 't_span'], float)[0])
            openfoam_vtu_folder = f"{output_folder_path}/{vtu_folder_path}/{t0}/"

        self.already_made_cfd_processed_results =   isfile(self.name_direction_vector) \
                                                    and isfile(self.name_velocity_vector) \
                                                    and isfile(self.name_phase_fraction) \
                                                    and ((not OpenCMP or isfile(self.name_direction_sol))
                                                        and (not OpenCMP or isfile(self.name_refined_mesh_opencmp))
                                                        and ((OpenCMP and isfile(name_velocity_info))
                                                            or (not OpenCMP
                                                                and isfile(openfoam_vtu_folder + "velocity")
                                                                and isfile(openfoam_vtu_folder + "direction"))
                                                            )
                                                    )

        self.already_made_cmesh                 = isfile(self.name_cmesh)
        """Bool indicating if the CMesh has already been created and can be loaded instead of needing to be created."""
        self.already_made_compartments          = isfile(self.name_compartments_pre)
        """Bool indicating if the compartments have already been created and can be loaded rather than neeing to be created."""
        self.already_made_compartment_network   = isfile(self.name_compartment_network) and isfile(self.name_compartments_post)
        """Bool indicating if the compartment network has already been created and can be loaded rather than needing to be created."""
        if OpenCMP:
            self.already_made_cm_info_vtu       = isfile(self.name_model_info_opencmp + '.vtu')
            """Bool indicating if the model visualization has already been created."""
        else:
            self.already_made_cm_info_vtu       = (    isfile(openfoam_vtu_folder + 'compartments_post')
                                                and isfile(openfoam_vtu_folder + 'compartments_pre')
                                                and isfile(openfoam_vtu_folder + 'dof_labels')
                                                and isfile(openfoam_vtu_folder + 'element_labels')
                                                and isfile(openfoam_vtu_folder + 'direction_avg_pre')
                                                and isfile(openfoam_vtu_folder + 'direction_avg_post'))
            """Bool indicating if the model visualization has already been created."""

        self.already_made_model_network         = isfile(self.name_model_network)
        """Bool indicating if the model network has already been created and can be loaded instead of needing to be created."""
        self.already_made_flows_and_upwind_file = isfile(self.name_flows_and_upwind)
        """Bool indicating if the facet flows have already been created and can be loaded instead of needing to be created."""

        self.need_opencmp_mesh = OpenCMP and (output_VTK
                                            or not (self.already_made_cmesh and self.already_made_cm_info_vtu))
        """Bool indicating if the OpenCMP mesh need to be loaded."""

timing_dict = {}

# The compartment model type is selected in the configuration file and can
# be either a CSTR or a PFR network, depending on the target reduced-order model.
compartment_model   = config_parser.get_item(['COMPARTMENT MODELLING',  'model'], str)
model   = config_parser.get_item(['COMPARTMENT MODELLING',  'model'], str)
cache_info          = CacheInfo(config_parser)
points_per_pfr      = config_parser.get_item(['SIMULATION', 'points_per_pfr'],   int)
output_folder_path  = config_parser.get_item(['SETUP', 'output_folder_path'], str) 
visualize_network   = config_parser.get_item(['POST-PROCESSING', 'network_diagram'], bool)
run_simulation      = config_parser.get_item(['SIMULATION', 'run'], bool)
calculate_rtd       = run_simulation and config_parser.get_item(['POST-PROCESSING', 'calculate_rtd'], bool)
should_plot_results = run_simulation and config_parser.get_item(['POST-PROCESSING', 'plot_results'], bool)
output_VTK          = run_simulation and config_parser.get_item(['POST-PROCESSING', 'output_VTK'], bool)

# ---------------------------------------------------------------------------
# 1) Load the CFD solution (velocity, direction, phase fraction)
# ---------------------------------------------------------------------------
start = perf_counter_ns()
if cache_info.already_made_cfd_processed_results:
    # If a previous run already exported the underlying arrays, reload them
    # instead of re-running the OpenFOAM/OpenCMP import.
    dir_vec = np.load(cache_info.name_direction_vector)
    vel_vec = np.load(cache_info.name_velocity_vector)
    phase_frac  = np.load(cache_info.name_phase_fraction)
else:
    # The imported solution stores the local flow direction, velocity field, and
    # phase-fraction information needed to build the mesh and compute fluxes.
    dir_vec, vel_vec, phase_frac = load_velocity_and_direction_openfoam(config_parser)
    np.save(cache_info.name_direction_vector, dir_vec)
    np.save(cache_info.name_velocity_vector,  vel_vec)

timing_dict["Load Solution"] = perf_counter_ns() - start

# ---------------------------------------------------------------------------
# 2) Build the computational mesh object (CMesh) from the loaded solution.
# ---------------------------------------------------------------------------
start = perf_counter_ns()
if cache_info.already_made_cmesh:
    with open(cache_info.name_cmesh, 'rb') as handle:
        c_mesh: CMesh = pickle.load(handle)
else:
    c_mesh = convert_mesh(config_parser, phase_frac, ngsolve_mesh=None)
    with open(cache_info.name_cmesh, 'wb') as handle:
        pickle.dump(c_mesh, handle, protocol=pickle.HIGHEST_PROTOCOL)
timing_dict['Create CMesh'] = perf_counter_ns() - start

if not cache_info.already_made_cfd_processed_results:
    output_vector_openfoam(c_mesh, config_parser, vel_vec, 'velocity')
    output_vector_openfoam(c_mesh, config_parser, dir_vec, 'direction')

# ---------------------------------------------------------------------------
# 3) Compute facet-based flow rates from the velocity field.
# ---------------------------------------------------------------------------
if cache_info.already_made_flows_and_upwind_file:
    flows_and_upwind: np.ndarray = np.load(cache_info.name_flows_and_upwind, allow_pickle=True)
else:
    flows_and_upwind = convert_velocities_to_flows(c_mesh, vel_vec)
    np.save(cache_info.name_flows_and_upwind, flows_and_upwind)

# ---------------------------------------------------------------------------
# 4) Compute the initial raw compartments from the flow direction
# ---------------------------------------------------------------------------
start = perf_counter_ns()
if cache_info.already_made_compartments:
    with open(cache_info.name_compartments_pre, 'rb') as handle:
        compartments_pre = pickle.load(handle)
else:
    # compartments_pre contains the first-pass compartment assignment before any
    # merging/simplification of small compartments.
    compartments_pre, _ = calculate_compartments(dir_vec, flows_and_upwind, c_mesh, config_parser)
    with open(cache_info.name_compartments_pre, 'wb') as handle:
        pickle.dump(compartments_pre, handle, protocol=pickle.HIGHEST_PROTOCOL)
timing_dict['Compartmentalize'] = perf_counter_ns() - start

if not cache_info.already_made_cm_info_vtu:
    output_compartment_average_direction_vector(c_mesh, config_parser, compartments_pre, dir_vec, 'direction_avg_pre')
    label_compartments_openfoam('compartments_pre', compartments_pre, config_parser)

# ---------------------------------------------------------------------------
# 5) Build the compartment network.
# ---------------------------------------------------------------------------
start = perf_counter_ns()
if cache_info.already_made_compartment_network:
    with open(cache_info.name_compartment_network, 'rb') as handle:
        compartment_network = pickle.load(handle)
    with open(cache_info.name_compartments_post, 'rb') as handle:
        compartments_post = pickle.load(handle)
    # This will have been loaded only for visualization purposes and can be deleted here to save RAM
    del compartments_pre
else:
    # create_compartment_network produces the merged compartments and the graph
    # representing how compartments exchange mass/flow.
    compartments_post, compartment_network = create_compartment_network(compartments_pre, c_mesh, dir_vec, flows_and_upwind, config_parser)
    with open(cache_info.name_compartments_post, 'wb') as handle:
        pickle.dump(compartments_post, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with open(cache_info.name_compartment_network, 'wb') as handle:
        pickle.dump(compartment_network, handle, protocol=pickle.HIGHEST_PROTOCOL)
timing_dict['Compartment Network'] = perf_counter_ns() - start
print("End COMPARTMENTALIZE")

# ---------------------------------------------------------------------------
# 6) Convert the compartment network to a model network of CSTR/PFR units.
# ---------------------------------------------------------------------------
start = perf_counter_ns()
if cache_info.already_made_model_network:
    with open(cache_info.name_model_network, 'rb') as handle:
        model_network = pickle.load(handle)
else:
    model_network = create_model_network(model, compartments_post, compartment_network, c_mesh, dir_vec, flows_and_upwind, config_parser)
    with open(cache_info.name_model_network, 'wb') as handle:
        pickle.dump(model_network, handle, protocol=pickle.HIGHEST_PROTOCOL)
timing_dict['Reactor Network'] = perf_counter_ns() - start

del compartment_network  # Changed when creating the PFR network, prevents accidentally using it wrong.

# ---------------------------------------------------------------------------
# Utility function to export element-to-model labels for OpenFOAM output:
#
# The original OpenCCM labeling routine was adapted here so it also returns the
# map from each mesh element to its corresponding reduced-order model unit.
# This mapping is later used to derive boundary conditions and to store compact
# model information for the optimization step.
# ---------------------------------------------------------------------------
def label_models_and_dof_openfoam(cmesh: CMesh, model_to_element_map: List[List[Tuple[float, int]]], config_parser: ConfigParser) -> None:
    points_per_pfr      = config_parser.get_item(['SIMULATION',             'points_per_pfr'],      int)
    model_name          = config_parser.get_item(['COMPARTMENT MODELLING',  'model'],               str)
    output_folder_path  = config_parser.get_item(['SETUP',                  'output_folder_path'],  str)
    vtu_folder_path     = config_parser.get_item(['POST-PROCESSING',        'vtu_dir'],             str)

    t0 = config_parser.get_list(['SIMULATION', 't_span'], float)[0]
    output_file_name = str(t0) + '/' + model_name + '_labels'
    output_file_path = output_folder_path + vtu_folder_path + output_file_name

    # Build a direct map from each mesh element to its reduced-order model index.
    element_to_model_map = -np.ones(len(cmesh.element_sizes), dtype=int)
    for model, distances_element in enumerate(model_to_element_map):
        for _, element in distances_element:
            element_to_model_map[element] = model
    write_buffer_to_file_openfoam(element_to_model_map, output_file_path, t0, model_name + " id", cmesh)

    output_file_name = str(t0) + '/dof_labels'
    output_file_path = output_folder_path + vtu_folder_path + output_file_name

    dof_to_element_map = create_dof_to_element_map(model_to_element_map, points_per_pfr)

    element_to_dof_map = -np.ones(len(cmesh.element_sizes), dtype=int)
    for dof, mapping in enumerate(dof_to_element_map):
        for element, _, _ in mapping:
            element_to_dof_map[element] = dof

    write_buffer_to_file_openfoam(element_to_dof_map, output_file_path, t0, "dof", cmesh)

    return element_to_model_map

if not cache_info.already_made_cm_info_vtu:
    label_elements_openfoam(c_mesh, config_parser)
    output_compartment_average_direction_vector(c_mesh, config_parser, compartments_post, dir_vec,'direction_avg_post')
    label_compartments_openfoam('compartments_post', compartments_post, config_parser)

    # The final map tells us, for each mesh element, which CSTR/PFR
    # it belongs to after compartment merging.
    element_to_model_map = label_models_and_dof_openfoam(c_mesh, model_network[-1], config_parser)

    print(" ===== Saving element_to_model_map =====")
    np.save("element_to_" + model + "_map_" + config + ".npy", element_to_model_map)

# Visualize the CSTR/PFR network if requested, in pdf format.
if visualize_network:
    visualize_model_network(model_network, compartments_post, c_mesh, dir_vec, config_parser)

# ============== From OpenCCM cstr_system.py and pfr_system.py - some parts eliminated ==============
# The following section converts the final model network into compact matrices and
# boundary maps that are convenient for later ODE/PDE simulation and optimization.

import os
from collections import defaultdict

connections, volumes, Q_connections, _, model_to_element_map = model_network

if compartment_model == 'cstr':
    # Maps inlets and outlets to the corresponding CSTR nodes.
    # These arrays are used later when assembling the FICM's
    # boundary conditions.
    inlet_map:  Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    outlet_map: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    num_cstrs   = len(connections)

    # Pre-divide the volumetric flow between reactors by the reactor volume.
    Q_div_v = np.zeros((num_cstrs, num_cstrs))
    Q_weight_inlets: Dict[int, List[float]] = defaultdict(list)
    points_for_bc: Dict[int, List[int]] = defaultdict(list)

    for id_cstr in sorted(connections.keys()):
        inlets, outlets = connections[id_cstr]

        for id_connection, id_cstr_other in inlets.items():
            if id_cstr_other < 0:  # Domain inlets, id_cstr_other is actually id_bc from grouped_bcs.id()
                # Each cstr only has one discretization point, id of that point is id of the cstr
                points_for_bc[id_cstr_other].append(id_cstr)
                Q_weight_inlets[id_cstr_other].append(Q_connections[id_connection] / volumes[id_cstr])
                inlet_map[id_cstr_other].append((id_cstr, id_connection))
            else:
                Q_div_v[id_cstr_other, id_cstr] += Q_connections[id_connection]

        for id_connection, id_cstr_other in outlets.items():
            if id_cstr_other < 0:  # Domain outlet.
                outlet_map[id_cstr_other].append((id_cstr, id_connection))
            Q_div_v[id_cstr, id_cstr] -= Q_connections[id_connection]

        Q_div_v[:, id_cstr] /= volumes[id_cstr]

    # Save the compartment network information for later simulation or optimization.
    print(" ============== saving CSTR-CM info ============== ")
    with h5py.File("./" + compartment_model + "_core_" + config + ".h5", "w") as f:
        f.create_dataset(
            "QdivV",
            data=Q_div_v,
            compression="gzip"
        )
        f.create_dataset(
            "volumes",
            data= volumes,
            compression="gzip"
        )

    with open("QdivV_for_InletCSTRs_" + config + ".json", 'w') as f2:
        json.dump(Q_weight_inlets[-1], f2)

    saving_outlet_map = np.array(dict(outlet_map)[-2])
    saving_inlet_map = np.array(dict(inlet_map)[-1])
    np.save("./cstr_outletmap_" + config + ".npy", saving_outlet_map)
    np.save("./cstr_inletmap_" + config + ".npy", saving_inlet_map)


elif compartment_model == 'pfr':
    assert points_per_pfr >= 2
    num_pfrs = len(connections)

    # Volumetric flowrate through a PFR, defined as the sum of the inflowing
    # connections to that PFR.
    Q_pfrs = np.zeros((num_pfrs,))
    for id_pfr in range(num_pfrs):
        for id_connection in connections[id_pfr][0].keys():
            Q_pfrs[id_pfr] += Q_connections[id_connection]

    # Normalize each connection by the total inflow of the receiving PFR so that
    # the weights sum to one at every reactor inlet.
    Q_weight = Q_connections.copy()
    for id_pfr, (inlet_info, _) in connections.items():
        for id_connection in inlet_info:
            Q_weight[id_connection] /= Q_pfrs[id_pfr]
    # Validate that Q_weights sum to 1 for each PFR.
    for id_pfr in connections:
        total = sum(Q_weight[id_connection] for id_connection in connections[id_pfr][0])
        assert np.isclose(total, 1)

    # Info for connections between PFRs
        # 1. PFR inlet node     (To know what value to assign it to)
        # 2. Connection ID      (For Q_weight)
        # 3. PFR outlet node    (To know what value to assign)
    connected_to_another_inlet = []
    Q_weight_inlets: Dict[int, List[float]] = defaultdict(list)
    points_for_bc: Dict[int, List[int]] = defaultdict(list)
    for id_pfr in range(num_pfrs):
        _inlets = connections[id_pfr][0]
        for id_connection, id_pfr_other_side in _inlets.items():
            if id_pfr_other_side >= 0:  # Connection to another PFR.
                connected_to_another_inlet.append(
                    [points_per_pfr * id_pfr,
                     id_connection,
                     points_per_pfr * (id_pfr_other_side + 1) - 1]
                )
            elif id_pfr_other_side < 0:  # Domain inlet BC.
                Q_weight_inlets[id_pfr_other_side].append(Q_weight[id_connection])
                points_for_bc[id_pfr_other_side].append(points_per_pfr * id_pfr)

    # Convert to a NumPy array to support the downstream numerical workflow.
    if len(connected_to_another_inlet) > 0:
        connected_to_another_inlet = np.array(connected_to_another_inlet, dtype=int)
    else:
        connected_to_another_inlet = np.array([[-1, -1, -1]], dtype=int)

    all_inlet_ids = points_per_pfr * np.arange(0, num_pfrs, dtype=int)

    inlet_map: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    outlet_map: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for pfr in connections.keys():
        inlets = connections[pfr][0]
        outlets = connections[pfr][1]

        for id_connection, id_pfr_other_side in inlets.items():
            if id_pfr_other_side < 0:  # Domain inlet.
                inlet_map[id_pfr_other_side].append((pfr, id_connection))

        for id_connection, id_pfr_other_side in outlets.items():
            if id_pfr_other_side < 0:  # Domain outlet.
                outlet_map[id_pfr_other_side].append((pfr, id_connection))

    print(" ============== saving PFR-CM info ============== ")
    with h5py.File("./" + compartment_model + "_core_" + config + ".h5", "w") as f:
        f.create_dataset(
            "Q_weight",
            data=Q_weight,
            compression="gzip"
        )
        f.create_dataset(
            "volumes",
            data=volumes,
            compression="gzip"
        )
        f.create_dataset(
            "Q_pfrs",
            data=Q_pfrs,
            compression="gzip"
        )
        f.create_dataset(
            "connected_to_another_inlet",
            data=connected_to_another_inlet,
            compression="gzip"
        )
    with open("compartment_to_pfr_map_" + config + ".json", "w") as f:
        json.dump({str(k): v for k, v in model_network[-2].items()}, f)

    saving_outlet_map = np.array(dict(outlet_map)[-2])
    saving_inlet_map = np.array(dict(inlet_map)[-1])
    np.save('./pfr_outletmap_' + config + '.npy', saving_outlet_map)
    np.save('./pfr_inletmap_' + config + '.npy', saving_inlet_map)


print(" ============== saving boundary info ============== ")
# ---------------------------------------------------------------------------
# Boundary export: determine, for each domain boundary facet, which
# model (CSTR/PFR) it belongs to. This is useful for setting heat
# transfer boundary conditions in the reduced model.
# ---------------------------------------------------------------------------

boundaries = [
    bc for bc in c_mesh.bc_to_facet_map
    if bc not in {"inlet", "outlet"}
]

for bc in boundaries:
    bcInfo = set()
    for fac in c_mesh.bc_to_facet_map[bc]:
        elem = c_mesh.facet_elements[fac][0]
        neighs = c_mesh.element_connectivity[elem]
        neighborModels = np.zeros(len(neighs))
        for nid, neigh in enumerate(neighs):
            neighborModels[nid] = element_to_model_map[neigh]
        mdl = np.unique(neighborModels[neighborModels != -1])
        if len(mdl) >= 1:
            bcInfo.update(mdl.astype(int))
    bcInfo = np.array(sorted(bcInfo), dtype=int)
    np.save("./" + compartment_model + "_" + bc + "_" + config + ".npy", bcInfo)
