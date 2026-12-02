# -*- coding: utf-8 -*-
"""
Created on Fri Sep 13 16:13:29 2024

This script generates preprocessed data from wireless communication scenarios, 
including token generation, patch creation, and data sampling for machine learning models.

@author: salikha4
"""

import gc

import gc

import psutil
import numpy as np
import os
from tqdm import tqdm
import time
import pickle
import DeepMIMOv3
import torch
from utils import plot_coverage, generate_gaussian_noise
#%% Scenarios List
def scenarios_list():
    """Returns an array of available scenarios."""
    return np.array([
        'city_18_denver', 'city_15_indianapolis', 'city_19_oklahoma', 
        'city_12_fortworth', 'city_11_santaclara', 'city_7_sandiego'
    ])

#%% Token Generation
def tokenizer(selected_scenario_names=None, manual_data=None, gen_raw=True, snr_db=None, cache_dir="/home/zhizhen/cached_patches", use_cache=True, domain_ad=True, feature_dim=16, normalize_channel=False, normalize_channel_wobias=False, n_subcarriers=32, n_sc_cut=32, normalize_channel_rms=False, save_cache=False, masked_ratio=0.15, use_true_grid_sampling=False):
    """
    Generates tokens by preparing and preprocessing the dataset.

    Args:
        scenario_idxs (list): Indices of the scenarios.
        gen_raw (bool): Whether to generate raw data. Defaults to False.
    
    Returns:
        preprocessed_data, sequence_length, element_length: Preprocessed data and related dimensions.
    """

    # if manual_data is not None:
    #     patches = patch_maker(np.expand_dims(np.array(manual_data), axis=1), snr_db=snr_db)
    # else:
    #     # Patch generation or loading
    #     if isinstance(selected_scenario_names, str):
    #         selected_scenario_names = [selected_scenario_names]
    #     deepmimo_data = [DeepMIMO_data_gen(scenario_name) for scenario_name in selected_scenario_names]
    #     n_scenarios = len(selected_scenario_names)
        
    #     cleaned_deepmimo_data = [deepmimo_data_cleaning(deepmimo_data[scenario_idx]) for scenario_idx in range(n_scenarios)]
        
    #     patches = [patch_maker(cleaned_deepmimo_data[scenario_idx], snr_db=snr_db) for scenario_idx in range(n_scenarios)]
    #     patches = np.vstack(patches)

    if sum((normalize_channel, normalize_channel_wobias, normalize_channel_rms)) > 1:
        raise ValueError("Channel normalization modes are mutually exclusive")
    if not 0.0 < masked_ratio <= 1.0:
        raise ValueError(f"masked_ratio must be in (0, 1], got {masked_ratio}")
    if snr_db is not None and not np.isfinite(snr_db):
        raise ValueError(f"snr_db must be finite or None, got {snr_db}")

    # Cache reads and writes are independent opt-in operations.
    if use_cache or save_cache:
        os.makedirs(cache_dir, exist_ok=True)
    preprocessed_data = []
    
    for scenario_idx, scenario_name in enumerate(selected_scenario_names):
        print(f"scenario {scenario_idx+1}/{len(selected_scenario_names)}: {scenario_name}")
        
        norm_tag = "rms" if normalize_channel_rms else ("norm05" if normalize_channel_wobias else ("norm01" if normalize_channel else "legacy"))
        snr_tag = "none" if snr_db is None else format(float(snr_db), ".12g").replace("-", "m").replace("+", "").replace(".", "p")
        ratio_tag = format(float(masked_ratio), ".12g").replace("-", "m").replace("+", "").replace(".", "p")
        grid_tag = "_gridtrue" if use_true_grid_sampling else ""
        cache_file = os.path.join(
            cache_dir,
            f"{scenario_name}_{'ad' if domain_ad else 'sf'}_{norm_tag}_sc{n_subcarriers}_cut{n_sc_cut}"
            f"_snr{snr_tag}_genraw{int(gen_raw)}_maskpixel_r{ratio_tag}{grid_tag}_masked_chs.pkl",
        )
        
        if use_cache and os.path.exists(cache_file):
            with open(cache_file, 'rb') as f:
                masked_chs = pickle.load(f)
            print(f"Loaded masked channels from cache for scenario {scenario_name}")
        else:
            data = DeepMIMO_data_gen(
                scenario_name,
                n_subcarriers=n_subcarriers,
                use_true_grid_sampling=use_true_grid_sampling,
            )
            data = deepmimo_data_cleaning(
                data,
                normalize_channel=(normalize_channel and not domain_ad),
                normalize_channel_wobias=(normalize_channel_wobias and not domain_ad),
                normalize_channel_rms=(normalize_channel_rms and not domain_ad),
                apply_legacy_scale=not domain_ad,
            )
            if domain_ad:
                data = to_angle_delay(data, n_sc_cut=n_sc_cut, scale_factor=1e6)
                if normalize_channel_rms:
                    data = normalize_channel_by_rms(data)
                elif normalize_channel or normalize_channel_wobias:
                    data = normalize_channel_to_unit_range(data, add_bias=normalize_channel)
            print(f"Generated AD domain channels: {domain_ad}")
            # generate masked channel and masked positions
            masked_chs = generate_masked_data(data, masked_ratio=masked_ratio, snr_db=snr_db, gen_raw=gen_raw)
            if save_cache:
                with open(cache_file, 'wb') as f:
                    pickle.dump(masked_chs, f)
                print(f"Saved masked channels to cache: {cache_file}")

        sample = gen_patch(masked_chs, c_h=32, c_w=n_sc_cut, n_h=np.sqrt(feature_dim).astype(int), n_w=np.sqrt(feature_dim).astype(int))
        preprocessed_data.extend(sample)
            
    # import pickle
    # with open('/teams/ius_1663576043/zxd_r/cached_patches/preprocessed_data_ad_2dpatch.pkl', 'wb') as f:
    #     pickle.dump(preprocessed_data, f)
            
    return preprocessed_data

#%%
def normalize_channel_to_unit_range(channels, eps=1e-12, add_bias=True):
    channels = np.asarray(channels, dtype=np.complex64)
    flat = channels.reshape(channels.shape[0], -1)
    scale = np.max(np.abs(flat), axis=1, keepdims=True)
    scale = np.maximum(scale, eps)
    normalized = flat / scale / 2.0
    if add_bias:
        normalized = normalized + (0.5 + 0.5j)
    return normalized.reshape(channels.shape).astype(np.complex64)


def normalize_channel_by_rms(channels, eps=1e-12):
    """Normalize each complex sample to mean energy 1/4 without adding a bias."""
    channels = np.asarray(channels, dtype=np.complex64)
    flat = channels.reshape(channels.shape[0], -1)
    power = np.abs(flat)
    np.square(power, out=power)
    mean_power = np.mean(power, axis=1, keepdims=True, dtype=np.float64)
    scale_rms = np.sqrt(mean_power + eps).astype(np.float32)
    normalized = flat / (2.0 * scale_rms)
    return normalized.reshape(channels.shape).astype(np.complex64)


def deepmimo_data_cleaning(deepmimo_data, normalize_channel=False, normalize_channel_wobias=False, apply_legacy_scale=True, normalize_channel_rms=False):
    if sum((normalize_channel, normalize_channel_wobias, normalize_channel_rms)) > 1:
        raise ValueError("Channel normalization modes are mutually exclusive")
    idxs = np.where(deepmimo_data['user']['LoS'] != -1)[0]
    cleaned_deepmimo_data = deepmimo_data['user']['channel'][idxs]
    if normalize_channel_rms:
        if apply_legacy_scale:
            cleaned_deepmimo_data = cleaned_deepmimo_data * np.float32(1e6)
        return normalize_channel_by_rms(cleaned_deepmimo_data)
    if normalize_channel or normalize_channel_wobias:
        return normalize_channel_to_unit_range(cleaned_deepmimo_data, add_bias=normalize_channel)
    if apply_legacy_scale:
        return cleaned_deepmimo_data * 1e6
    return cleaned_deepmimo_data

def to_angle_delay(channels, n_sc_cut=32, chunk_size=4096, scale_factor=1.0):
    """
    converts the space-frequency domain channel data to the angle-delay domain by applying FFT and IFFT.
    
    Args:
        channels: Complex channel, shape (n_samples, n_antennas, n_subcarriers)
    
    Returns:
        angle_delay: angle-delay domain channel, shape (n_samples, n_antennas, n_subcarriers)
    """
    if n_sc_cut <= 0 or n_sc_cut > channels.shape[3]:
        raise ValueError(f"n_sc_cut must be in [1, {channels.shape[3]}], got {n_sc_cut}")
    output_shape = channels.shape[:3] + (n_sc_cut,)
    angle_delay = np.empty(output_shape, dtype=np.complex64)
    for start in range(0, channels.shape[0], chunk_size):
        end = min(start + chunk_size, channels.shape[0])
        block = channels[start:end]
        if scale_factor != 1.0:
            block = block * np.float32(scale_factor)
        transformed = np.fft.fft(block, axis=2)
        transformed = np.fft.ifft(transformed, axis=3)
        angle_delay[start:end] = transformed[:, :, :, :n_sc_cut]
    return angle_delay


def generate_masked_data(data, masked_ratio=0.15,snr_db=None, gen_raw=False):
    """
    Generates masked channel data and corresponding masked positions for a given user.

    Args:
        data (dict): DeepMIMO dataset for the scenario.
        masked_ratio (float): Ratio of the data to be masked. Defaults to 0.15.
        snr_db (float): Signal-to-noise ratio in decibels for adding noise. If None, no noise is added. Defaults to None.
        gen_raw (bool): Whether to generate raw data without masking. Defaults to False.  
    Returns:        
        masked_channels (numpy array): Masked channel data for the user.
        masked_pix (numpy array): Original channel values at the masked positions.
        masked_pos (numpy array): Positions of the masked data.
    """
    channel = data.reshape((data.shape[0], -1)).astype(np.csingle)
    if snr_db is not None:
        channel += generate_gaussian_noise(channel, snr_db)
    n_pixels = channel.shape[1]
    n_masks = int(masked_ratio * n_pixels)
    channel_complex = np.hstack((channel.real, channel.imag))
    masked_chs = []
    for user_idx in tqdm(range(0, len(channel_complex)), desc="Generating masked data"):
        masked_pos_real_user = np.random.choice(range(0, channel.shape[1]), size=n_masks, replace=False)
        masked_pos_imag_user = masked_pos_real_user + n_pixels
        masked_pos_user = np.hstack((masked_pos_real_user, masked_pos_imag_user))
        masked_pix_user = channel_complex[user_idx, masked_pos_user].copy()
        if not gen_raw:
            rnd_num = np.random.rand(len(masked_pos_user))
            for i, pos in enumerate(masked_pos_user):
                if rnd_num[i] < 0.1:
                    channel_complex[user_idx, pos] = np.random.rand()
                elif rnd_num[i] < 0.9:
                    channel_complex[user_idx, pos] = 0.1 * np.ones_like(channel_complex[user_idx, pos])
        masked_chs.append([channel_complex[user_idx], masked_pix_user, masked_pos_user])

    return masked_chs

def gen_patch(masked_chs, c_h=32, c_w=32, n_h=8, n_w=8):
    """
    Generates patches from the masked channel data.

    Args:
        masked_chs (numpy array): Masked channel data for all users.
        n_h (int): Size of patches along the height dimension. Defaults to 8.
        n_w (int): Size of patches along the width dimension. Defaults to 8.
    Returns:
        preprocessed_data (list): Generated patches, masked_pix, masked_pos from the masked channel data.
    """
    n_patch_h = c_h // n_h
    n_patch_w = c_w // n_w
    patch_dim = n_h * n_w
    
    real_indices = []
    imag_indices = []
    for i in range(n_patch_h):
        for j in range(n_patch_w):
            real_indices.append((i, j))
            imag_indices.append((i, j))
    
    preprocessed_data = []
    
    for channel_complex_user, masked_pix_user, masked_pos_user in tqdm(masked_chs, desc="Generating patches"):
        real = channel_complex_user[:c_h*c_w].reshape(c_h, c_w)
        imag = channel_complex_user[c_h*c_w:].reshape(c_h, c_w)
        
        patches = np.zeros((n_patch_h * n_patch_w * 2 + 1, n_h, n_w), dtype=np.float32)
        patches[0] = 0.2 * np.ones((n_h, n_w))
        
        for idx, (i, j) in enumerate(real_indices, start=1):
            patch = real[i*n_h:(i+1)*n_h, j*n_w:(j+1)*n_w]
            patches[idx] = patch
        
        offset = len(real_indices) + 1
        for idx, (i, j) in enumerate(imag_indices, start=offset):
            patch = imag[i*n_h:(i+1)*n_h, j*n_w:(j+1)*n_w]
            patches[idx] = patch
        
        preprocessed_data.append([patches, masked_pix_user, masked_pos_user])
    
    return preprocessed_data


#%% Patch Creation
def patch_maker(original_ch, patch_size=16, norm_factor=1e6, snr_db=None):
    """
    Creates patches from the dataset based on the scenario.

    Args:-
        patch_size (int): Size of each patch.
        scenario (str): Selected scenario for data generation.
        gen_deepMIMO_data (bool): Whether to generate DeepMIMO data.
        norm_factor (int): Normalization factor for channels.

    Returns:
        patch (numpy array): Generated patches.
    """
    flat_channels = original_ch.reshape((original_ch.shape[0], -1)).astype(np.csingle)
    if snr_db is not None:
        flat_channels += generate_gaussian_noise(flat_channels, snr_db)
        
    flat_channels_complex = np.hstack((flat_channels.real, flat_channels.imag))
        
    # Create patches
    n_patches = flat_channels_complex.shape[1] // patch_size
    patch = np.zeros((len(flat_channels_complex), n_patches, patch_size))
    for idx in range(n_patches):
        patch[:, idx, :] = flat_channels_complex[:, idx * patch_size:(idx + 1) * patch_size]
    
    return patch

#%% Data Generation for Scenario Areas
def DeepMIMO_data_gen(scenario, n_subcarriers=32, use_true_grid_sampling=False):
    """
    Generates or loads data for a given scenario.

    Args:
        scenario (str): Scenario name.
        gen_deepMIMO_data (bool): Whether to generate DeepMIMO data.
        save_data (bool): Whether to save generated data.
    
    Returns:
        data (dict): Loaded or generated data.
    """
    import DeepMIMOv3
    
    parameters, row_column_users, n_ant_bs, n_ant_ue, n_subcarriers = get_parameters(
        scenario, n_subcarriers=n_subcarriers
    )
    
    deepMIMO_dataset = DeepMIMOv3.generate_data(parameters)
    if use_true_grid_sampling:
        # DeepMIMO already returns the users belonging to user_rows and respects
        # scenario grid metadata (O1_3p5 has both 181- and 361-user rows).
        # Skipping legacy rectangular resampling matches LWM memmap's sample set.
        return deepMIMO_dataset[0]
    uniform_idxs = uniform_sampling(deepMIMO_dataset, [1, 1], len(parameters['user_rows']), 
                                    users_per_row=row_column_users[scenario]['n_per_row'])
    data = select_by_idx(deepMIMO_dataset, uniform_idxs)[0]
        
    return data

#%%%
def get_parameters(scenario, n_subcarriers=32):
    
    n_ant_bs = 32 
    n_ant_ue = 1
    scs = 30e3
        
    row_column_users = {
    'asu_campus1': {
        'n_rows': 321,
        'n_per_row': 411
    },
    'Boston5G_3p5': {
        'n_rows': [812,1622],
        'n_per_row': 595 
    },
    'city_0_newyork': {
        'n_rows': 44,
        'n_per_row': 117
    },
    'city_1_losangeles': {
        'n_rows': 57,
        'n_per_row': 81
    },
    'city_2_chicago': {
        'n_rows': 56,
        'n_per_row': 80
    },
    'city_3_houston': {
        'n_rows': 62,
        'n_per_row': 81
    },
    'city_4_phoenix': {
        'n_rows': 79,
        'n_per_row': 86
    },
    'city_5_philadelphia': {
        'n_rows': 96,
        'n_per_row': 66
    },
    'city_6_miami': {
        'n_rows': 80,
        'n_per_row': 87 
    },
    'city_8_dallas': {
        'n_rows': 83,
        'n_per_row': 76
    },
    'city_9_sanfrancisco': {
        'n_rows': 79,
        'n_per_row': 83
    },
    'city_10_austin': {
        'n_rows': 102,
        'n_per_row': 55
    },
    'city_13_columbus': {
        'n_rows': 71,
        'n_per_row': 96
    },
    'city_17_seattle': {
        'n_rows': 74,
        'n_per_row': 82
    },
    'O1_3p5': {
        'n_rows': 5203,
        'n_per_row': 181
    },
    'city_18_denver': {
        'n_rows': 85,
        'n_per_row': 82
    },
    'city_15_indianapolis': {
        'n_rows': 80,
        'n_per_row': 79
    },
    'city_19_oklahoma': {
        'n_rows': 82,
        'n_per_row': 75
    },
    'city_12_fortworth': {
        'n_rows': 86,
        'n_per_row': 72
    },
    'city_11_santaclara': {
        'n_rows': 47,
        'n_per_row': 114
    },
    'city_7_sandiego': {
        'n_rows': 71,
        'n_per_row': 83
    }}
    
    parameters = DeepMIMOv3.default_params()
    parameters['dataset_folder'] = './scenarios'
    parameters['scenario'] = scenario
    
    if scenario == 'O1_3p5':
        parameters['active_BS'] = np.array([4])
    elif scenario in ['city_18_denver', 'city_15_indianapolis']:
        parameters['active_BS'] = np.array([3])
    else:
        parameters['active_BS'] = np.array([1])
        
    if scenario == 'Boston5G_3p5':
        parameters['user_rows'] = np.arange(row_column_users[scenario]['n_rows'][0],
                                            row_column_users[scenario]['n_rows'][1])
    else:
        parameters['user_rows'] = np.arange(row_column_users[scenario]['n_rows'])
    parameters['bs_antenna']['shape'] = np.array([n_ant_bs, 1]) # Horizontal, Vertical 
    parameters['bs_antenna']['rotation'] = np.array([0,0,-135]) # (x,y,z)
    parameters['ue_antenna']['shape'] = np.array([n_ant_ue, 1])
    parameters['enable_BS2BS'] = False
    parameters['OFDM']['subcarriers'] = n_subcarriers
    parameters['OFDM']['selected_subcarriers'] = np.arange(n_subcarriers)
    
    parameters['OFDM']['bandwidth'] = scs * n_subcarriers / 1e9
    parameters['num_paths'] = 20
    
    return parameters, row_column_users, n_ant_bs, n_ant_ue, n_subcarriers

#%% Sample Generation
def make_sample(user_idx, patch, word2id, n_patches, n_masks, patch_size, gen_raw=False):
    """
    Generates a sample for each user, including masking and tokenizing.

    Args:
        user_idx (int): Index of the user.
        patch (numpy array): Patches data.
        word2id (dict): Dictionary for special tokens.
        n_patches (int): Number of patches.
        n_masks (int): Number of masks.
        patch_size (int): Size of each patch.
        gen_raw (bool): Whether to generate raw tokens.

    Returns:
        sample (list): Generated sample for the user.
    """
    
    tokens = patch[user_idx]
    input_ids = np.vstack((word2id['[CLS]'], tokens))
    
    real_tokens_size = int(n_patches / 2)
    masks_pos_real = np.random.choice(range(0, real_tokens_size), size=n_masks, replace=False)
    masks_pos_imag = masks_pos_real + real_tokens_size
    masked_pos = np.hstack((masks_pos_real, masks_pos_imag)) + 1
    
    masked_tokens = []
    for pos in masked_pos:
        original_masked_tokens = input_ids[pos].copy()
        masked_tokens.append(original_masked_tokens)
        if not gen_raw:
            rnd_num = np.random.rand()
            if rnd_num < 0.1:
                input_ids[pos] = np.random.rand(patch_size)
            elif rnd_num < 0.9:
                input_ids[pos] = word2id['[MASK]']
                
    return [input_ids, masked_tokens, masked_pos]


#%% Sampling and Data Selection
def uniform_sampling(dataset, sampling_div, n_rows, users_per_row):
    """
    Performs uniform sampling on the dataset.

    Args:
        dataset (dict): DeepMIMO dataset.
        sampling_div (list): Step sizes along [x, y] dimensions.
        n_rows (int): Number of rows for user selection.
        users_per_row (int): Number of users per row.

    Returns:
        uniform_idxs (numpy array): Indices of the selected samples.
    """
    cols = np.arange(users_per_row, step=sampling_div[0])
    rows = np.arange(n_rows, step=sampling_div[1])
    uniform_idxs = np.array([j + i * users_per_row for i in rows for j in cols])
    
    return uniform_idxs

def select_by_idx(dataset, idxs):
    """
    Selects a subset of the dataset based on the provided indices.

    Args:
        dataset (dict): Dataset to trim.
        idxs (numpy array): Indices of users to select.

    Returns:
        dataset_t (list): Trimmed dataset based on selected indices.
    """
    dataset_t = []  # Trimmed dataset
    for bs_idx in range(len(dataset)):
        dataset_t.append({})
        for key in dataset[bs_idx].keys():
            dataset_t[bs_idx]['location'] = dataset[bs_idx]['location']
            dataset_t[bs_idx]['user'] = {k: dataset[bs_idx]['user'][k][idxs] for k in dataset[bs_idx]['user']}
    
    return dataset_t

#%% Save and Load Utilities
def save_var(var, path):
    """
    Saves a variable to a pickle file.

    Args:
        var (object): Variable to be saved.
        path (str): Path to save the file.

    Returns:
        None
    """
    path_full = path if path.endswith('.p') else (path + '.pickle')    
    with open(path_full, 'wb') as handle:
        pickle.dump(var, handle)

def load_var(path):
    """
    Loads a variable from a pickle file.

    Args:
        path (str): Path of the file to load.

    Returns:
        var (object): Loaded variable.
    """
    path_full = path if path.endswith('.p') else (path + '.pickle')
    with open(path_full, 'rb') as handle:
        var = pickle.load(handle)
    
    return var

#%% Label Generation
def label_gen(task, data, scenario, n_beams=64, domain_ad=False):
    
    idxs = np.where(data['user']['LoS'] != -1)[0]
            
    if task == 'LoS_NLoS_Classification':
        label = data['user']['LoS'][idxs]
        
        losChs = np.where(data['user']['LoS'] == -1, np.nan, data['user']['LoS'])
        plot_coverage(data['user']['location'], losChs)
        label = label.astype(int)
        
    elif task == 'Beam_Prediction':
        parameters, row_column_users = get_parameters(scenario)[:2]
        n_users = len(data['user']['channel'])
        n_subbands = 1
        fov = 180

        # Setup Beamformers
        beam_angles = np.around(np.arange(-fov/2, fov/2+.1, fov/(n_beams-1)), 2)

        F1 = np.array([steering_vec(parameters['bs_antenna']['shape'], 
                                    phi=azi*np.pi/180, 
                                    kd=2*np.pi*parameters['bs_antenna']['spacing']).squeeze()
                       for azi in beam_angles])

        full_dbm = np.zeros((n_beams, n_subbands, n_users), dtype=float)
        for ue_idx in tqdm(range(n_users), desc='Computing the channel for each user'):
            if data['user']['LoS'][ue_idx] == -1:
                full_dbm[:,:,ue_idx] = np.nan
            else:
                chs = F1 @ data['user']['channel'][ue_idx]
                full_linear = np.abs(np.mean(chs.squeeze().reshape((n_beams, n_subbands, -1)), axis=-1))
                full_dbm[:,:,ue_idx] = np.around(20*np.log10(full_linear) + 30, 1)

        best_beams = np.argmax(np.mean(full_dbm,axis=1), axis=0)
        best_beams = best_beams.astype(float)
        best_beams[np.isnan(full_dbm[0,0,:])] = np.nan
        
        plot_coverage(data['user']['location'], best_beams)
        
        label = best_beams[idxs]
        label = label.astype(int)

    elif task == 'ChannelCharting':
        
        label = data['user']['location'][:,:2][idxs].astype(np.float32)
        
    elif task == 'ChannelEstimation':
        
        channels = data['user']['channel'][idxs] * 1e6
        if domain_ad:
            channels = to_angle_delay(channels)
        label = np.stack([channels.real, channels.imag], axis=1).astype(np.float32)
        label = label.squeeze(2)
        
    return label

def steering_vec(array, phi=0, theta=0, kd=np.pi):
    idxs = DeepMIMOv3.ant_indices(array)
    resp = DeepMIMOv3.array_response(idxs, phi, theta+np.pi/2, kd)
    return resp / np.linalg.norm(resp)

def label_prepend(deepmimo_data, preprocessed_chs, task, scenario_idxs, n_beams=64, domain_ad=True):
    labels = []
    for scenario_idx in scenario_idxs:
        scenario_name = scenarios_list()[scenario_idx]
        data = deepmimo_data[scenario_idx]
        labels.extend(label_gen(task, data, scenario_name, n_beams=n_beams, domain_ad=domain_ad))
    
    preprocessed_chs = [preprocessed_chs[i] + [labels[i]] for i in range(len(preprocessed_chs))]
    
    return preprocessed_chs

def create_labels(task, scenario_names, n_beams=64):
    labels = []
    if isinstance(scenario_names, str):
        scenario_names = [scenario_names]
    for scenario_name in scenario_names:
        data = DeepMIMO_data_gen(scenario_name)
        labels.extend(label_gen(task, data, scenario_name, n_beams=n_beams))
    return torch.as_tensor(labels)
#%%

def plot_sample(H_data, save_path, filename="sample_plot.png"):
        # De-centralize (same as in evaluator)
    
    # Calculate magnitude (I^2 + Q^2) for visualization
    magnitude = np.sqrt(H_data[0]**2 + H_data[1]**2)
    
    # Create figure
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Use imshow with proper interpolation and colormap to match MATLAB imagesc
    im = ax.imshow(magnitude, 
                cmap='jet',  # MATLAB's default colormap
                interpolation='nearest',  # MATLAB-like sharp pixels
                aspect='auto',
                origin='lower')  # MATLAB's default origin
    
    ax.set_title('Channel Magnitude Heatmap', fontsize=14, fontweight='bold')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Magnitude', fontsize=12)
    
    plt.tight_layout()
    
    # Save figure
    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)
        full_path = os.path.join(save_path, filename)
        plt.savefig(full_path, dpi=300, bbox_inches='tight', facecolor='white')
    
    plt.close(fig)  # Close figure to free memory
    pass
