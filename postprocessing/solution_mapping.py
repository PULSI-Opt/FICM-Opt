# ============================================================================
# This script maps the optimal solution found from compartmental model back
# onto the system's original domain using OpenCCM package features.
#
# The user needs to provide the optimal solution file name after running 
# the current script. This could be any json file saved by optimization
# scripts in case_studies folder. For example:
# "pfr_opt_GPU_298pfrs_400tsupports_3vsupports_400tf_CONFIG_Temp.json"
# Additionally, since it runs OpenCCM compartmentalization again, CFD files 
# and CONFIG file should also be provided in the current working path.
#
# ============================================================================


# ============== imports ==============
import re
from pathlib import Path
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


# The compartment model type is selected in the configuration file and can
# be either a CSTR or a PFR network, depending on the target reduced-order model.
compartment_model   = config_parser.get_item(['COMPARTMENT MODELLING',  'model'], str)
cache_info          = CacheInfo(config_parser)
points_per_pfr      = config_parser.get_item(['SIMULATION', 'points_per_pfr'],   int)
output_folder_path  = config_parser.get_item(['SETUP', 'output_folder_path'], str) 

# ---------------------------------------------------------------------------
# 1) Load
# ---------------------------------------------------------------------------
with open(cache_info.name_cmesh, 'rb') as handle:
    c_mesh: CMesh = pickle.load(handle)

with open(cache_info.name_compartments_post, 'rb') as handle:
    compartments_post = pickle.load(handle)

with open(cache_info.name_model_network, 'rb') as handle:
    model_network = pickle.load(handle)

element_to_model_map =  np.load("element_to_" + compartment_model + "_map_" + config + ".npy")

# ---------------------------------------------------------------------------

import os
from collections import defaultdict

connections, volumes, Q_connections, _, model_to_element_map = model_network

solution_file = input("Enter the snolution filename: ").strip()

if compartment_model == 'cstr':
    num_cstrs   = len(connections)
    inlet_map:  Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    outlet_map: Dict[int, List[Tuple[int, int]]] = defaultdict(list)

    for id_cstr in sorted(connections.keys()):
        inlets, outlets = connections[id_cstr]

        for id_connection, id_cstr_other in inlets.items():
            if id_cstr_other < 0:  # Domain inlets
                inlet_map[id_cstr_other].append((id_cstr, id_connection))

        for id_connection, id_cstr_other in outlets.items():
            if id_cstr_other < 0:  # Domain outlet.
                outlet_map[id_cstr_other].append((id_cstr, id_connection))


    with open(solution_file, "r") as f:
        opt_data = json.load(f)
    
    match_t = re.search(r"_(\d+)tsupports", solution_file)
    if match_t is None:
        raise ValueError(f"Could not find a number before 'tsupports' in {solution_file}")
    num_t = int(match_t.group(1))
    
    match_tf = re.search(r"_(\d+)tf", solution_file)
    if match_tf is None:
        raise ValueError(f"Could not find a number before 'tf' in {solution_file}")
    tf = int(match_tf.group(1))

    opt_data_reshaped = np.array(opt_data).reshape(num_t, num_cstrs).transpose()

    opt_t = np.linspace(0,tf,num_t)
    c = np.zeros((1, num_cstrs, num_t))

    for indx in range(num_cstrs):
        c[0][indx,:] = opt_data_reshaped[indx,:]

    system_results = c, opt_t, dict(inlet_map), dict(outlet_map)

    convert_to_vtu_and_save(False, compartment_model,
                            system_results, model_network, compartments_post, config_parser, c_mesh,
                            OpenCMP_mesh=None,
                            n_vec=None)
elif compartment_model == 'pfr':
    num_pfrs = len(connections)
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

    with open(solution_file, "r") as f:
        opt_data = json.load(f)
    
    match_t = re.search(r"_(\d+)tsupports", solution_file)
    if match_t is None:
        raise ValueError(f"Could not find a number before 'tsupports' in {solution_file}")
    num_t = int(match_t.group(1))

    match_v = re.search(r"_(\d+)vsupports", solution_file)
    if match_v is None:
            raise ValueError(f"Could not find a number before 'vsupports' in {solution_file}")
    num_v = int(match_v.group(1))
    
    match_tf = re.search(r"_(\d+)tf", solution_file)
    if match_tf is None:
        raise ValueError(f"Could not find a number before 'tf' in {solution_file}")
    tf = int(match_tf.group(1))

    opt_t = np.linspace(0,tf,num_t)
    opt_data_reshaped = np.array(opt_data, dtype=float).reshape((num_pfrs, num_t, num_v),order="F")

    c = np.zeros((1, num_pfrs*points_per_pfr, num_t))

    for indx in range(num_pfrs):
        c[0][indx*points_per_pfr,:] = opt_data_reshaped[indx,:,0]
        c[0][indx*points_per_pfr+1,:] = opt_data_reshaped[indx,:,2]

    system_results = c, opt_t, dict(inlet_map), dict(outlet_map)

    convert_to_vtu_and_save(False, compartment_model,
                            system_results, model_network, compartments_post, config_parser, c_mesh,
                            OpenCMP_mesh=None,
                            n_vec=None)
