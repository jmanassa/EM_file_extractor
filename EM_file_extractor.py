import os
import shutil
import matplotlib
matplotlib.use("Agg")          # renders to files only, never to screen
import matplotlib.pyplot as plt
plt.ioff()
import ncempy.io as nio
from ncempy.io import dm
import numpy as np
from tifffile import imwrite
import hyperspy.api as hs
import datetime
from rsciio.emd import file_reader
from PIL import Image
import math
import pandas as pd
from scipy.signal import savgol_filter
import py4DSTEM.io.filereaders.empad as empad_reader
import py4DSTEM
from py4DSTEM import show
import xml.etree.ElementTree as ET
import re
import glob
import csv
import io


def tilt_token(deg):
    # filename-safe token like: Alpha+64.995deg or Alpha-10.250deg
    if deg is None:
        return "AlphaNA"
    return f"{deg:+.3f}deg"


use_original_filenames = False
is_tomography = False


def process_files():
    global use_original_filenames, is_tomography

    # Ask user whether to use timestamp-based naming
    choice = input(">Do you like saving your data the smarter, superior way? (using timestamps ofc) (Y/n): ").strip().lower()
    if choice == 'n':
        print('>smh')
        use_original_filenames = True
    else:
        use_original_filenames = False

    # Ask whether this is tomography
    tomo_choice = input(">Is this tomography? (y/N): ").strip().lower()
    is_tomography = (tomo_choice == 'y')

    # Ask ONCE whether to process EMPAD acquisitions
    empad_choice = input(">Process EMPAD acquisitions? (y/N): ").strip().lower()
    process_empad = (empad_choice == 'y')

    root_directory = input("Please enter the root directory path: ").strip()
    if not root_directory:
        print("No directory selected. Exiting.")
        return

    output_directory = os.path.join(root_directory, 'Extracted_Data')
    raw_data_directory = os.path.join(root_directory, 'Raw_Data')
    ensure_dir(output_directory)
    ensure_dir(raw_data_directory)

    # Move all contents of the root directory to Raw_Data first
    move_to_raw_data(root_directory, raw_data_directory)

    all_files = []
    for dirpath, _, files in os.walk(raw_data_directory):
        for fname in files:
            all_files.append(os.path.join(dirpath, fname))

    # NEW: detect and process OneView frame sequences first
    consumed_oneview_files = process_oneview_sequences(raw_data_directory, output_directory, all_files)

    # Process everything else normally
    search_and_process(raw_data_directory, output_directory, all_files, consumed_oneview_files)

    # Run EMPAD processing only if enabled
    if process_empad:
        empad_root = raw_data_directory
        process_empad_acquisitions(empad_root, output_directory)
    else:
        print(">EMPAD processing skipped.")

    print("Files processed successfully!")

    # Remove all contents in the root directory except Extracted_Data and Raw_Data
    clean_root_directory(root_directory)


def move_to_raw_data(root_directory, raw_data_directory):
    for item in os.listdir(root_directory):
        item_path = os.path.join(root_directory, item)
        if item not in ['Extracted_Data', 'Raw_Data']:
            shutil.move(item_path, raw_data_directory)


def search_and_process(raw_data_directory, output_directory, all_files, consumed_files=None):
    if consumed_files is None:
        consumed_files = set()

    # Process files and save to Extracted_Data directory
    for i, file in enumerate(all_files):
        if file.startswith('.') or os.path.isdir(file):
            continue

        # Skip OneView frame files that were already consumed into a stack
        if file in consumed_files:
            print(f"Skipping OneView frame already stacked: {os.path.basename(file)}")
            continue

        print('File in progress:', os.path.basename(file))
        if file.endswith(".dm4") or file.endswith(".dm3"):
            if "Analytical" in file:
                if "EELS" in file:
                    print(">Analytical DM4 detected.")
                    process_dm4_file_analytical(file, output_directory)
                else:
                    print(">Imaging DM4 detected.")
                    process_dm4_file(file, output_directory)
            elif "SI" in file:
                if "Picker" not in file:
                    print(">EELS DM4 detected.")
                    process_dm4_eels_file(file, output_directory)
            else:
                print(">Imaging DM4 detected.")
                process_dm4_file(file, output_directory)

        elif file.endswith(".emd"):
            try:
                print(">EMD file detected.")
                process_emd_file(file, output_directory)
            except Exception as e:
                print(f"Error processing file {file}: {e}")

        else:
            continue  # Skip other files

        print(f'Processed {i + 1}/{len(all_files)} files')


def clean_root_directory(root_directory):
    for item in os.listdir(root_directory):
        item_path = os.path.join(root_directory, item)
        if item not in ['Extracted_Data', 'Raw_Data']:
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.unlink(item_path)
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)


def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)


# =========================
# NEW: OneView stack logic
# =========================

def is_oneview_frame_dm4(filepath, raw_data_directory):
    """
    Detects paths like:
    Raw_Data/12/Hour_00/Minute_00/Second_01/14_Hour_00_Minute_00_Second_01_Frame_0000.dm4
    """
    rel_path = os.path.relpath(filepath, raw_data_directory)
    parts = rel_path.split(os.sep)

    if len(parts) < 5:
        return False

    dataset_folder = parts[0]
    hour_folder = parts[1]
    minute_folder = parts[2]
    second_folder = parts[3]
    filename = parts[4]

    if not re.fullmatch(r'Hour_\d+', hour_folder, re.IGNORECASE):
        return False
    if not re.fullmatch(r'Minute_\d+', minute_folder, re.IGNORECASE):
        return False
    if not re.fullmatch(r'Second_\d+', second_folder, re.IGNORECASE):
        return False
    if not re.search(r'_Frame_\d+\.(dm4|dm3)$', filename, re.IGNORECASE):
        return False

    return True


def parse_oneview_sort_key(filepath, raw_data_directory):
    rel_path = os.path.relpath(filepath, raw_data_directory)
    parts = rel_path.split(os.sep)

    hour = int(re.search(r'Hour_(\d+)', parts[1], re.IGNORECASE).group(1))
    minute = int(re.search(r'Minute_(\d+)', parts[2], re.IGNORECASE).group(1))
    second = int(re.search(r'Second_(\d+)', parts[3], re.IGNORECASE).group(1))
    frame_match = re.search(r'_Frame_(\d+)\.(dm4|dm3)$', parts[4], re.IGNORECASE)
    frame = int(frame_match.group(1)) if frame_match else 0

    return (hour, minute, second, frame)


def discover_oneview_sequences(raw_data_directory, all_files):
    """
    Groups OneView frame DM4s by the first folder directly under Raw_Data.
    Example:
        Raw_Data/11/... -> one stack
        Raw_Data/12/... -> another stack
    """
    grouped = {}

    for filepath in all_files:
        if not (filepath.lower().endswith(".dm4") or filepath.lower().endswith(".dm3")):
            continue
        if not is_oneview_frame_dm4(filepath, raw_data_directory):
            continue

        rel_path = os.path.relpath(filepath, raw_data_directory)
        dataset_folder = rel_path.split(os.sep)[0]
        grouped.setdefault(dataset_folder, []).append(filepath)

    # Sort each group by hour / minute / second / frame
    for dataset_folder in grouped:
        grouped[dataset_folder] = sorted(
            grouped[dataset_folder],
            key=lambda x: parse_oneview_sort_key(x, raw_data_directory)
        )

    return grouped


def process_oneview_sequences(raw_data_directory, output_directory, all_files):
    consumed_files = set()
    grouped_sequences = discover_oneview_sequences(raw_data_directory, all_files)

    if not grouped_sequences:
        print(">No OneView frame sequences detected.")
        return consumed_files

    print(f">Detected {len(grouped_sequences)} OneView frame sequence dataset(s).")

    for dataset_folder, frame_files in grouped_sequences.items():
        try:
            print(f">Processing OneView stack for dataset folder: {dataset_folder} ({len(frame_files)} frames)")
            process_oneview_stack(dataset_folder, frame_files, raw_data_directory, output_directory)
            consumed_files.update(frame_files)
        except Exception as e:
            print(f"Error processing OneView stack for dataset {dataset_folder}: {e}")

    return consumed_files


def process_oneview_stack(dataset_folder, frame_files, raw_data_directory, output_directory):
    global use_original_filenames, is_tomography

    if not frame_files:
        return

    # Read first frame for metadata and naming
    first_file = frame_files[0]
    first_dm = dm.fileDM(first_file)
    first_dm4 = nio.dm.dmReader(first_file)
    first_preview = first_dm.getDataset(0)['data']
    first_metadata = first_dm.getMetadata(0)

    # Build stack
    stack_frames = []
    expected_shape = np.shape(first_preview)

    for fp in frame_files:
        try:
            f = dm.fileDM(fp)
            img = f.getDataset(0)['data']
            if np.shape(img) != expected_shape:
                print(f"Skipping frame with mismatched shape: {fp}")
                continue
            stack_frames.append(img.astype(np.float32))
        except Exception as e:
            print(f"Skipping unreadable OneView frame {fp}: {e}")

    if not stack_frames:
        print(f"No valid frames found for OneView dataset {dataset_folder}.")
        return

    stack_array = np.stack(stack_frames, axis=0)

    # Output folders always under TEM for OneView diffraction stacks
    destination_folder = 'TEM'
    jpeg_subfolder = os.path.join(output_directory, destination_folder, 'JPEG')
    tiff_info_subfolder = os.path.join(output_directory, destination_folder, 'TIFS_INFO')
    ensure_dir(jpeg_subfolder)
    ensure_dir(tiff_info_subfolder)

    # Pixel size / FOV
    try:
        pixel_unit = np.array(first_dm4['pixelUnit'])[0]
        pixel_size = np.array(first_dm4['pixelSize'])[0]
    except Exception:
        pixel_unit = 'px'
        pixel_size = 1.0

    frame_shape = np.shape(first_preview)
    try:
        fov_x = round(frame_shape[0] * pixel_size, 2)
        fov_y = round(frame_shape[1] * pixel_size, 2)
    except Exception:
        fov_x = 0.0
        fov_y = 0.0

    unit_repr = "nm⁻¹" if str(pixel_unit) == "1/nm" else str(pixel_unit)

    # Tilt tag
    alpha_tilt = first_metadata.get('Microscope Info Stage Position Stage Alpha', None)
    alpha_tag = tilt_token(alpha_tilt)

    # Acquisition time from first frame
    if use_original_filenames:
        filename_base = f"{dataset_folder}_OneView_{len(stack_frames)}_frame_stack"
    else:
        acq_time_str = first_metadata.get('DataBar Acquisition Time', None)
        if acq_time_str:
            acquisition_time_parts = acq_time_str.split(":")
            hour = int(acquisition_time_parts[0])
            if acq_time_str.endswith('PM') and hour != 12:
                hour += 12
            acquisition_time = f"{hour:02d}_{acquisition_time_parts[1]}_{acquisition_time_parts[2][:-3]}"
        else:
            acquisition_time = "UnknownTime"

        if is_tomography:
            filename_base = (
                f"{alpha_tag}_{acquisition_time}_Dataset_{dataset_folder}"
                f"_FOV_{fov_x:.2f}x{fov_y:.2f}_{unit_repr}_{len(stack_frames)}_frame_stack"
            )
        else:
            filename_base = (
                f"{acquisition_time}_Dataset_{dataset_folder}"
                f"_FOV_{fov_x:.2f}x{fov_y:.2f}_{unit_repr}_{alpha_tag}_{len(stack_frames)}_frame_stack"
            )
        filename_base = filename_base.rstrip("0").rstrip(".")

    tiff_output_path = os.path.join(tiff_info_subfolder, f'{filename_base}.tif')
    jpeg_output_path = os.path.join(jpeg_subfolder, f'{filename_base}.jpeg')
    txt_output_path = os.path.join(tiff_info_subfolder, f'{filename_base}_info.txt')

    # Save stack as one TIFF stack
    imwrite(tiff_output_path, stack_array.astype(np.float32), imagej=True)

    # Save one JPEG preview only (first frame)
    jpeg_preview = first_preview
    if jpeg_preview.dtype != np.uint8:
        min_val = np.min(jpeg_preview)
        max_val = np.max(jpeg_preview)
        if max_val > min_val:
            jpeg_preview = (255 * (jpeg_preview - min_val) / (max_val - min_val)).astype(np.uint8)
        else:
            jpeg_preview = np.zeros_like(jpeg_preview, dtype=np.uint8)

    image = Image.fromarray(jpeg_preview)
    image.save(jpeg_output_path, format='JPEG')

    # Build metadata text
    file_info = f"Original Dataset Folder: {os.path.join(raw_data_directory, dataset_folder)}\n"
    file_info += f"Stack Type: OneView in-situ diffraction frame sequence\n"
    file_info += f"Number of Frames in Stack: {len(stack_frames)}\n"
    file_info += f"First Frame File: {frame_files[0]}\n"
    file_info += f"Last Frame File: {frame_files[-1]}\n"

    try:
        file_info += f"Acquisition Date: {first_metadata['DataBar Acquisition Date']}\n"
    except Exception:
        pass
    try:
        file_info += f"Acquisition Time (first frame): {first_metadata['DataBar Acquisition Time']}\n"
    except Exception:
        pass
    try:
        file_info += f"Signal: {first_metadata['DataBar Signal Name']}\n"
    except Exception:
        pass
    try:
        file_info += f"Magnification: {first_metadata['Microscope Info Formatted Indicated Mag']}\n"
    except Exception:
        pass
    try:
        file_info += f"Voltage: {first_metadata['Microscope Info Formatted Voltage']}\n"
    except Exception:
        pass
    try:
        file_info += f"Imaging Mode: {first_metadata['Microscope Info Illumination Mode']}\n"
    except Exception:
        file_info += "Imaging Mode: TEM\n"
    try:
        file_info += f"Camera Length: {first_metadata['Microscope Info STEM Camera Length']} mm\n"
    except Exception:
        pass

    file_info += f"Single Frame Matrix Size: {frame_shape}\n"
    file_info += f"Stack Matrix Size: {np.shape(stack_array)}\n"
    file_info += f"Pixel Size: {pixel_size} {pixel_unit}\n"
    file_info += f"FOV: {fov_x} {pixel_unit} x {fov_y} {pixel_unit}\n"

    if alpha_tilt is not None:
        file_info += f"Alpha tilt: {alpha_tilt:.3f} degrees\n"

    try:
        conv = first_metadata.get('Microscope Info Convergence Angle (mrad)', None)
        if conv not in (None, 0, 0.0):
            file_info += f"Convergence angle: {conv:.3f} mrad\n"
    except Exception:
        pass

    try:
        spot_idx = first_metadata.get('Microscope Info Spot size index', None)
        if spot_idx not in (None, -1):
            file_info += f"Spot size: {spot_idx}\n"
    except Exception:
        pass

    # Add sorted frame listing
    file_info += "\nFrame Order:\n"
    for idx, fp in enumerate(frame_files):
        rel_fp = os.path.relpath(fp, raw_data_directory)
        file_info += f"{idx:05d}: {rel_fp}\n"

    with open(txt_output_path, 'w') as f:
        f.write(file_info)


def process_emd_file(filepath, output_directory):
    global use_original_filenames, is_tomography

    base_filename = os.path.splitext(os.path.basename(filepath))[0]
    file = file_reader(filepath)
    file_length = len(file)

    # Build a list of (index, mapped_title), but skip any dataset titled "DCFI"
    title_mapping = {
        'DFS(0,4)': 'DPC_A',
        'DFS(1,5)': 'DPC_B',
        'DFS(2,6)': 'DPC_C',
        'DFS(3,7)': 'DPC_D',
        'iDPC': 'Velox_iDPC',
        'dDPC': 'Velox_dDPC',
        'A-C': 'DPC_A-C',
        'B-D': 'DPC_B-D'
    }
    valid_indices = []
    dataset_title_list = []
    for i in range(file_length):
        raw_title = file[i]['metadata']['General']['title']
        mapped = title_mapping.get(raw_title, raw_title)
        if mapped == "DCFI":
            continue
        valid_indices.append(i)
        dataset_title_list.append(mapped)

    # If nothing remains except DCFI, bail out
    if not valid_indices:
        return

    # Choose the first non-DCFI index for naming and preview
    idx0 = valid_indices[0]
    dataset_title = dataset_title_list[0]

    # Extract pixel_size, pixel_unit, fov_x, fov_y
    try:
        metadata0 = file_reader(filepath)[0]['original_metadata']
        if metadata0['BinaryResult']['Detector'] == 'BM-Ceta':
            pixel_size = float(metadata0['BinaryResult']['PixelSize']['width'])
            pixel_unit = metadata0['BinaryResult']['PixelUnitX']
            if pixel_unit == 'm':
                pixel_size *= 1e9
                pixel_unit = 'nm'
            elif pixel_unit == '1/m':
                pixel_size *= 1e-9
                pixel_unit = 'nm^-1'
            elif pixel_unit == '1/nm':
                pixel_unit = 'nm^-1'
            image_size_x = float(metadata0['BinaryResult']['ImageSize']['width'])
            image_size_y = float(metadata0['BinaryResult']['ImageSize']['height'])
            fov_x = round(image_size_x * pixel_size, 2)
            fov_y = round(image_size_y * pixel_size, 2)
        else:
            pixel_unit = file_reader(filepath)[0]['original_metadata']['BinaryResult']['PixelUnitX']
            pixel_size = file_reader(filepath)[0]['original_metadata']['BinaryResult']['PixelSize']['height']
            if pixel_unit == 'm':
                pixel_size = np.round(np.float32(pixel_size) * 1e9, 7)
                pixel_unit = 'nm'
                fov_x = np.round(
                    np.float32(file_reader(filepath)[0]['original_metadata']['Optics']['FullScanFieldOfView']['x'])
                    * 1e9, 2)
                fov_y = np.round(
                    np.float32(file_reader(filepath)[0]['original_metadata']['Optics']['FullScanFieldOfView']['y'])
                    * 1e9, 2)
            elif pixel_unit == 'nm':
                fov_x = np.round(
                    np.float32(file_reader(filepath)[0]['original_metadata']['Optics']['FullScanFieldOfView']['x']), 2)
                fov_y = np.round(
                    np.float32(file_reader(filepath)[0]['original_metadata']['Optics']['FullScanFieldOfView']['y']), 2)
    except KeyError:
        pixel_size = 1.0
        pixel_unit = 'px'
        fov_x = 0.0
        fov_y = 0.0

    # Build filename_base and info_filename_base
    if use_original_filenames:
        filename_base = base_filename
        info_filename_base = base_filename
    else:
        acquisition_time_ts = file_reader(filepath)[0]['original_metadata']['Acquisition']['AcquisitionStartDatetime']['DateTime']
        acquisition_time = str(datetime.datetime.fromtimestamp(int(acquisition_time_ts)))[11:].replace(":", "_")
        preview_data = file[idx0]['data']
        if preview_data.ndim == 3:
            num_slices = preview_data.shape[0]
            filename_base = f'{acquisition_time}_FOV_{fov_x:.2f}x{fov_y:.2f}_{pixel_unit}_{dataset_title}_{num_slices}_stack'
        else:
            filename_base = f'{acquisition_time}_FOV_{fov_x:.2f}x{fov_y:.2f}_{pixel_unit}_{dataset_title}'
        filename_base = filename_base.rstrip("0").rstrip(".")
        info_filename_base = f'{acquisition_time}_FOV_{fov_x:.2f}x{fov_y:.2f}_{pixel_unit}'.rstrip("0").rstrip(".")
    # --- TOMOGRAPHY TILT POSITIONING (EMD) ---
    try:
        alpha_tilt_radians = float(
            file_reader(filepath)[0]['original_metadata']['Stage']['AlphaTilt']
        )
        alpha_tilt_degrees = alpha_tilt_radians * (180 / math.pi)
        alpha_tag = tilt_token(alpha_tilt_degrees)

        if (not use_original_filenames) and is_tomography:
            filename_base      = f"{alpha_tag}_{filename_base}"
            info_filename_base = f"{alpha_tag}_{info_filename_base}"
        else:
            filename_base      = f"{filename_base}_{alpha_tag}"
            info_filename_base = f"{info_filename_base}_{alpha_tag}"
    except Exception:
        pass

    # Determine main folder
    detector = file_reader(filepath)[0]['original_metadata']['BinaryResult']['Detector']
    main_folder = 'TEM' if detector == 'BM-Ceta' else 'STEM'

    # Decide whether to create a nested subfolder based on number of non-DCFI datasets
    if len(valid_indices) > 1:
        jpeg_subfolder = os.path.join(output_directory, main_folder, 'JPEG', info_filename_base)
        tiff_info_subfolder = os.path.join(output_directory, main_folder, 'TIFS_INFO', info_filename_base)
    else:
        # Only one non-DCFI dataset: write files directly under JPEG and TIFS_INFO
        jpeg_subfolder = os.path.join(output_directory, main_folder, 'JPEG')
        tiff_info_subfolder = os.path.join(output_directory, main_folder, 'TIFS_INFO')

    ensure_dir(jpeg_subfolder)
    ensure_dir(tiff_info_subfolder)

    # Write out TIFF (stack) or single image using the first non-DCFI dataset
    preview = file[idx0]['data']
    if preview.ndim == 3:
        tiff_output_path = os.path.join(tiff_info_subfolder, f'{filename_base}.tif')
        imwrite(tiff_output_path, preview.astype(np.float32), imagej=True)
        jpeg_preview = preview[0]
    else:
        tiff_output_path = os.path.join(tiff_info_subfolder, f'{filename_base}.tif')
        imwrite(tiff_output_path, preview.astype(np.float32))
        jpeg_preview = preview

    # Normalize for JPEG
    if jpeg_preview.dtype != np.uint8:
        min_val = np.min(jpeg_preview)
        max_val = np.max(jpeg_preview)
        if max_val > min_val:
            jpeg_preview = (255 * (jpeg_preview - min_val) / (max_val - min_val)).astype(np.uint8)
        else:
            jpeg_preview = np.zeros_like(jpeg_preview, dtype=np.uint8)

    jpeg_output_path = os.path.join(jpeg_subfolder, f'{filename_base}.jpeg')
    image = Image.fromarray(jpeg_preview)
    image.save(jpeg_output_path, format='JPEG')

    # Compute electron dose and write metadata .txt
    try:
        beam_current = np.float32(file_reader(filepath)[0]['original_metadata']['Optics']['LastMeasuredScreenCurrent'])
        dwell_time = (np.float32(file_reader(filepath)[0]['original_metadata']['Scan']['FrameTime'])
                      if detector == 'BM-Ceta'
                      else np.float32(file_reader(filepath)[0]['original_metadata']['Scan']['DwellTime']))
        elementary_charge = 1.602e-19
        electrons_per_second = beam_current / elementary_charge
        area_per_pixel = pixel_size ** 2
        electron_dose = ((electrons_per_second * dwell_time) / area_per_pixel) * (preview.shape[0] if preview.ndim == 3 else 1)
    except Exception:
        electron_dose = 0.0

    # Build metadata info text
    file_info = f"Microscope: {file_reader(filepath)[0]['original_metadata']['Instrument']['InstrumentModel']}\n"
    file_info += f"Original File: {filepath}\n"
    try:
        acq_dt = datetime.datetime.fromtimestamp(int(file_reader(filepath)[0]['original_metadata']['Acquisition']['AcquisitionStartDatetime']['DateTime']))
        file_info += f"Acquisition Date: {acq_dt.date()}\n"
        file_info += f"Acquisition Time: {acq_dt.time()}\n"
    except Exception:
        pass
    file_info += "Detectors: " + ", ".join(dataset_title_list) + "\n"
    try:
        file_info += f"C1: {file_reader(filepath)[0]['original_metadata']['CustomProperties']['Aperture[C1].Name']['value']}\n"
    except:
        file_info += "No C1 Aperture Value Found\n"
    try:
        file_info += f"C2: {file_reader(filepath)[0]['original_metadata']['CustomProperties']['Aperture[C2].Name']['value']}\n"
    except:
        file_info += "No C2 Aperture Value Found\n"
    try:
        file_info += f"C3: {file_reader(filepath)[0]['original_metadata']['CustomProperties']['Aperture[C3].Name']['value']}\n"
    except:
        file_info += "No C3 Aperture Value Found\n"
    try:
        file_info += f"OBJ: {file_reader(filepath)[0]['original_metadata']['CustomProperties']['Aperture[OBJ].Name']['value']}\n"
    except:
        file_info += "No Objective Aperture Value Found\n"
    try:
        file_info += f"SA: {file_reader(filepath)[0]['original_metadata']['CustomProperties']['Aperture[SA].Name']['value']}\n\n"
    except:
        file_info += "No Selective Area Aperture Value Found\n"
    try:
        file_info += f"Magnification: {round(float(file_reader(filepath)[0]['original_metadata']['CustomProperties']['StemMagnification']['value']))/1e3}kx\n"
    except:
        pass
    try:
        file_info += f"Voltage: {int(file_reader(filepath)[0]['original_metadata']['Optics']['AccelerationVoltage'])/1e3} KeV\n"
    except:
        pass
    try:
        file_info += f"Beam Convergence: {np.round(np.float16(file_reader(filepath)[0]['original_metadata']['Optics']['BeamConvergence'])*1e3, 3)} mm\n"
    except:
        pass
    try:
        file_info += f"Spot Size: {int(file_reader(filepath)[0]['original_metadata']['Optics']['SpotIndex'])}\n"
    except:
        pass
    try:
        file_info += f"Dwell Time: {np.round(dwell_time*1e6, 2)} µs\n"
        file_info += f"Beam Current: {np.round(beam_current*1e12, 2)} pA\n"
        file_info += f"Electron Dose: {electron_dose} e-/nm^2\n"
    except:
        pass
    try:
        file_info += f"Camera Length: {np.round(np.float16(file_reader(filepath)[0]['original_metadata']['Optics']['CameraLength'])*1e3)} mm\n"
    except:
        pass
    file_info += f"Pixel Size: {pixel_size} {pixel_unit}\n\n"
    if detector == 'BM-Ceta':
        file_info += f"Matrix Size: ({image_size_x}, {image_size_y})\n"
    else:
        try:
            scan_size = file_reader(filepath)[0]['original_metadata']['Scan']['ScanSize']
            file_info += f"Matrix Size: ({scan_size['height']}, {scan_size['width']})\n"
        except:
            pass
    file_info += f"FOV: {fov_x} {pixel_unit} x {fov_y} {pixel_unit}\n"
    try:
        alpha_tilt_radians = float(file[0]['original_metadata']['Stage']['AlphaTilt'])
        beta_tilt_radians  = float(file[0]['original_metadata']['Stage']['BetaTilt'])
        alpha_tilt_degrees = alpha_tilt_radians * (180 / math.pi)
        beta_tilt_degrees  = beta_tilt_radians * (180 / math.pi)
        file_info += f"Alpha tilt: {alpha_tilt_degrees:.3f} degrees\n"
        file_info += f"Beta tilt: {beta_tilt_degrees:.3f} degrees\n\n"
    except Exception:
        pass

    txt_output_path = os.path.join(output_directory, main_folder, 'TIFS_INFO', f'{info_filename_base}_info.txt')
    with open(txt_output_path, 'w') as f:
        f.write(file_info)


def process_dm4_file(filepath, output_directory):
    global use_original_filenames, is_tomography
    try:
        base_filename = os.path.splitext(os.path.basename(filepath))[0]
        file = dm.fileDM(filepath)
        dm4 = nio.dm.dmReader(filepath)
        pixelUnit = dm4['pixelUnit']
        pixelSize = dm4['pixelSize']
        tags = file.allTags
        preview_metadata = file.getMetadata(0)
        imaging_mode = preview_metadata['Microscope Info Illumination Mode']
        preview = file.getDataset(0)['data']

        # Build file_info text
        file_info = f"Microscope: {tags['.ImageList.2.ImageTags.Session Info.Items.3.Value']}\n"
        file_info += f"Original File: {filepath}\n"
        file_info += f"Acquisition Date: {preview_metadata['DataBar Acquisition Date']}\n"
        file_info += f"Acquisition Time: {preview_metadata['DataBar Acquisition Time']}\n"
        file_info += f"Signal: {preview_metadata['DataBar Signal Name']}\n"
        file_info += f"Magnification: {preview_metadata['Microscope Info Formatted Indicated Mag']}\n"
        file_info += f"Voltage: {preview_metadata['Microscope Info Formatted Voltage']}\n"
        file_info += f"Imaging Mode: {imaging_mode}\n"
        file_info += f"Camera Length: {preview_metadata['Microscope Info STEM Camera Length']} mm\n"
        file_info += f"Matrix Size: {np.shape(preview)}\n"
        file_info += f"Pixel Size: {np.array(pixelSize)[0]:.5f} {np.array(pixelUnit)[0]}\n"
        alpha_tilt = preview_metadata.get('Microscope Info Stage Position Stage Alpha', None)
        if alpha_tilt is not None:
            file_info += f"Alpha tilt: {alpha_tilt:.3f} degrees\n"

        conv = preview_metadata.get('Microscope Info Convergence Angle (mrad)', None)
        if conv not in (None, 0, 0.0):
            file_info += f"Convergence angle: {conv:.3f} mrad\n"

        spot_idx  = preview_metadata.get('Microscope Info Spot size index', None)
        if spot_idx not in (None, -1):
            file_info += f"Spot size: {spot_idx}\n"

        fov_um = preview_metadata.get('Microscope Info Field of View (µm)', None)
        if fov_um not in (None, 0, 0.0):
            file_info += f"Field of view: {fov_um:.3f} µm\n"

        emit_uA = preview_metadata.get('Microscope Info Emission Current (µA)', None)
        probe_nA = preview_metadata.get('Microscope Info Probe Current (nA)', None)

        if emit_uA not in (None,):
            if emit_uA == 0.0:
                file_info += "Emission current: 0.0 µA (not reported / unreliable)\n"
            else:
                file_info += f"Emission current: {emit_uA:.3f} µA\n"

        if probe_nA not in (None,):
            if probe_nA == 0.0:
                file_info += "Probe current: 0.0 nA (not reported / unreliable)\n"
            else:
                file_info += f"Probe current: {probe_nA:.3f} nA\n"

        vendor = preview_metadata.get('Microscope Info Type Vendor', None)
        model  = preview_metadata.get('Microscope Info Type Model', None)
        comm   = preview_metadata.get('Microscope Info Type Communication type', None)

        if any(v not in (None, '') for v in (vendor, model, comm)):
            file_info += "Instrument:\n"
            if vendor:
                file_info += f"  Vendor: {vendor}\n"
            if model:
                file_info += f"  Model: {model}\n"
            if comm:
                file_info += f"  Communication: {comm}\n"

        # Determine destination folder
        if imaging_mode == 'STEM':
            destination_folder = 'STEM'
        elif imaging_mode == 'TEM':
            destination_folder = 'TEM'
        else:
            destination_folder = 'Other'

        JPEG_subfolder = os.path.join(output_directory, destination_folder, 'JPEG')
        tiff_info_subfolder = os.path.join(output_directory, destination_folder, 'TIFS_INFO')
        ensure_dir(JPEG_subfolder)
        ensure_dir(tiff_info_subfolder)

        if use_original_filenames:
            filename_base = base_filename
        else:
            acq_time_str = preview_metadata['DataBar Acquisition Time']
            acquisition_time_parts = acq_time_str.split(":")
            hour = int(acquisition_time_parts[0])
            if acq_time_str.endswith('PM') and hour != 12:
                hour += 12
            acquisition_time = f"{hour}_{acquisition_time_parts[1]}_{acquisition_time_parts[2][:-3]}"

            fov_x = round(np.shape(preview)[0] * np.array(pixelSize)[0], 2)
            fov_y = round(np.shape(preview)[1] * np.array(pixelSize)[0], 2)
            unit_repr = "nm⁻¹" if np.array(pixelUnit)[0] == "1/nm" else np.array(pixelUnit)[0]

            alpha_tilt = preview_metadata.get('Microscope Info Stage Position Stage Alpha', None)
            alpha_tag = tilt_token(alpha_tilt)

            if is_tomography:
                filename_base = f'{alpha_tag}_{acquisition_time}_FOV_{fov_x:.2f}x{fov_y:.2f}_{unit_repr}'.rstrip("0").rstrip(".")
            else:
                filename_base = f'{acquisition_time}_FOV_{fov_x:.2f}x{fov_y:.2f}_{unit_repr}_{alpha_tag}'.rstrip("0").rstrip(".")

        JPEG_output_path = os.path.join(JPEG_subfolder, f'{filename_base}.jpeg')
        tiff_output_path = os.path.join(tiff_info_subfolder, f'{filename_base}.tif')
        txt_output_path = os.path.join(tiff_info_subfolder, f'{filename_base}_info.txt')

        fig, ax = plt.subplots(figsize=(3, 3))
        ax.imshow(preview, cmap='gray')
        ax.set_xticks([])
        ax.set_yticks([])
        plt.savefig(JPEG_output_path, bbox_inches='tight', pad_inches=0)
        plt.close('all')

        imwrite(tiff_output_path, preview.astype(np.float32))

        with open(txt_output_path, 'w') as f:
            f.write(file_info)

    except Exception:
        pass


def process_dm4_file_analytical(filepath, output_directory):
    global use_original_filenames, is_tomography

    try:
        base_filename = os.path.splitext(os.path.basename(filepath))[0]
        file = dm.fileDM(filepath)
        dm4 = nio.dm.dmReader(filepath)

        pixelUnit = dm4['pixelUnit']
        pixelSize = dm4['pixelSize']
        tags = file.allTags
        preview_metadata = file.getMetadata(0)
        imaging_mode = preview_metadata['Microscope Info Imaging Mode']
        acq_date_raw = preview_metadata['EELS Acquisition Date']
        acq_time_raw = preview_metadata['EELS Acquisition End time']
        data = dm4['data']

        # Build file_info text
        file_info = f"Original File: {filepath}\n"
        file_info += f"Acquisition Date: {acq_date_raw}\n"
        file_info += f"EELS Acquisition Start Time: {preview_metadata['EELS Acquisition Start time']}\n"
        file_info += f"EELS Acquisition End Time: {acq_time_raw}\n"
        file_info += f"EELS Integration Time (s): {preview_metadata['EELS Acquisition Integration time (s)']}\n"
        file_info += f"Voltage: {preview_metadata['Microscope Info Formatted Voltage']}\n"
        file_info += f"Imaging Mode: {imaging_mode}\n"
        file_info += f"Camera Length: {preview_metadata['Microscope Info STEM Camera Length']} mm\n"
        file_info += f"Acquisition Device Temperature (C): {preview_metadata['Acquisition Device Temperature (C)']}\n"
        file_info += f"Start Energy: {tags['.ImageList.2.ImageTags.Elemental Quantification.State.Elemental Parameters.Start Energy']} eV\n"
        file_info += f"End Energy: {tags['.ImageList.2.ImageTags.Elemental Quantification.State.Elemental Parameters.End Energy']} eV\n"
        file_info += f"Dispersion (eV/Ch): {preview_metadata['Calibrations Dimension 1 Scale']}\n"
        file_info += f'Matrix Size: {np.shape(data)[0]}\n'
        alpha_tilt = preview_metadata.get('Microscope Info Stage Position Stage Alpha', None)
        if alpha_tilt is not None:
            file_info += f"Alpha tilt: {alpha_tilt:.3f} degrees\n"

        conv = preview_metadata.get('Microscope Info Convergence Angle (mrad)', None)
        if conv not in (None, 0, 0.0):
            file_info += f"Convergence angle: {conv:.3f} mrad\n"

        spot_idx  = preview_metadata.get('Microscope Info Spot size index', None)
        if spot_idx not in (None, -1):
            file_info += f"Spot size: {spot_idx}\n"

        fov_um = preview_metadata.get('Microscope Info Field of View (µm)', None)
        if fov_um not in (None, 0, 0.0):
            file_info += f"Field of view: {fov_um:.3f} µm\n"

        emit_uA = preview_metadata.get('Microscope Info Emission Current (µA)', None)
        probe_nA = preview_metadata.get('Microscope Info Probe Current (nA)', None)

        if emit_uA not in (None,):
            if emit_uA == 0.0:
                file_info += "Emission current: 0.0 µA (not reported / unreliable)\n"
            else:
                file_info += f"Emission current: {emit_uA:.3f} µA\n"

        if probe_nA not in (None,):
            if probe_nA == 0.0:
                file_info += "Probe current: 0.0 nA (not reported / unreliable)\n"
            else:
                file_info += f"Probe current: {probe_nA:.3f} nA\n"

        vendor = preview_metadata.get('Microscope Info Type Vendor', None)
        model  = preview_metadata.get('Microscope Info Type Model', None)
        comm   = preview_metadata.get('Microscope Info Type Communication type', None)

        if any(v not in (None, '') for v in (vendor, model, comm)):
            file_info += "Instrument:\n"
            if vendor:
                file_info += f"  Vendor: {vendor}\n"
            if model:
                file_info += f"  Model: {model}\n"
            if comm:
                file_info += f"  Communication: {comm}\n"

        illum_mode = preview_metadata.get('Microscope Info Illumination Mode', None)

        if illum_mode in ('STEM', 'TEM'):
            destination_folder = illum_mode
        else:
            destination_folder = 'STEM'

        if use_original_filenames:
            filename_base = base_filename
        else:
            time_parts = acq_time_raw.strip().split()
            h, m, s = map(int, time_parts[0].split(':'))
            period = time_parts[1].upper()

            if period == 'PM' and h != 12:
                h += 12
            elif period == 'AM' and h == 12:
                h = 0

            formatted_time = f"{h:02d}_{m:02d}_{s:02d}"

            alpha_tilt = preview_metadata.get('Microscope Info Stage Position Stage Alpha', None)
            alpha_tag = tilt_token(alpha_tilt)
            unit_repr = "nm⁻¹" if np.array(pixelUnit)[0] == "1/nm" else np.array(pixelUnit)[0]
            if is_tomography:
                filename_base = f"{alpha_tag}_{formatted_time}_{unit_repr}_EELS_Spectrum"
            else:
                filename_base = f"{formatted_time}_{unit_repr}_{alpha_tag}_EELS_Spectrum"

        destination_path = os.path.join(output_directory, destination_folder)
        ensure_dir(destination_path)

        jpeg_output_dir = os.path.join(destination_path, "JPEG")
        tifs_info_dir   = os.path.join(destination_path, "TIFS_INFO")

        ensure_dir(jpeg_output_dir)
        ensure_dir(tifs_info_dir)

        txt_output_path = os.path.join(tifs_info_dir, f"{filename_base}_info.txt")
        csv_path        = os.path.join(tifs_info_dir, f"{filename_base}.csv")
        jpeg_path       = os.path.join(jpeg_output_dir, f"{filename_base}.jpeg")

        data_filtered = data.copy()
        for i in range(1, len(data) - 1):
            left = data[i - 1]
            right = data[i + 1]
            if data[i] >= 3 * max(left, right):
                data_filtered[i] = (left + right) / 2
        data = data_filtered

        start_energy = float(tags['.ImageList.2.ImageTags.Elemental Quantification.State.Elemental Parameters.Start Energy'])
        end_energy = float(tags['.ImageList.2.ImageTags.Elemental Quantification.State.Elemental Parameters.End Energy'])
        x_axis = np.linspace(start_energy, end_energy, len(data))
        last_quarter = data[len(data) * 3 // 4:]
        mean_last_quarter = np.mean(last_quarter)
        y_limit = 40 * mean_last_quarter
        window_length = min(200, len(data) // 2 * 2 - 1)
        polyorder = 3
        data_smooth = savgol_filter(data, window_length=window_length, polyorder=polyorder)

        plt.figure(figsize=(14, 5))
        plt.plot(x_axis, data, linewidth=1, label="Filtered Data", color="#ff895f")
        if mean_last_quarter < 700:
            plt.plot(x_axis, data_smooth, linewidth=2, color="black", label="Smoothed Fit")
        plt.title("EELS Spectrum")
        plt.xlabel("Relative Energy Loss (eV)")
        plt.ylabel("Intensity")
        plt.ylim(0, y_limit)
        plt.xlim(x_axis[0], x_axis[-1])
        tick_values = np.arange(np.ceil(start_energy / 50) * 50, end_energy + 1, 50)
        tick_positions = [x_axis[np.abs(x_axis - val).argmin()] for val in tick_values]
        plt.xticks(tick_positions, labels=[f"{int(val)}" for val in tick_values])
        plt.grid(axis='x', linestyle='--', linewidth=0.5)
        plt.legend()
        plt.tight_layout()

        with open(txt_output_path, 'w') as f:
            f.write(file_info)

        plt.savefig(jpeg_path, format="jpeg", dpi=300)
        pd.DataFrame(data, columns=["Intensity"]).to_csv(csv_path, index_label="Channel")
        plt.close()

    except Exception:
        pass


def process_dm4_eels_file(filepath, output_directory):
    file = dm.fileDM(filepath)
    tags = file.allTags

    # Check minimum dataset count
    if file.numObjects < 3:
        print(f"Skipping {os.path.basename(filepath)}: only {file.numObjects - 1} real dataset(s) found.")
        return

    # Preview/HAADF/EELS data
    try:
        preview = file.getDataset(0)['data']
        HAADF = file.getDataset(1)['data']
        EELS_A = file.getDataset(2)['data']
    except Exception as e:
        print(f"❌ Dataset access error in {os.path.basename(filepath)}: {e}")
        return
    EELS_A_metadata = file.getMetadata(2)
    dm4 = nio.dm.dmReader(filepath)
    pixelUnit = dm4['pixelUnit']
    pixelSize = dm4['pixelSize']
    preview_metadata = file.getMetadata(0)
    alpha_tilt = file.getMetadata(0).get('Microscope Info Stage Position Stage Alpha', None)
    alpha_tag = tilt_token(alpha_tilt)

    if alpha_tilt is not None:
        alpha_tilt_str = f"Alpha{alpha_tilt:+.3f}deg"
    else:
        alpha_tilt_str = None

    parent_folder = os.path.basename(os.path.dirname(filepath))

    acq_time_str = preview_metadata.get('DataBar Acquisition Time', None)
    if not acq_time_str:
        print(f"⚠️ Missing 'DataBar Acquisition Time' for {os.path.basename(filepath)}. Skipping.")
        return

    parts = acq_time_str.split(":")
    hour = int(parts[0])
    if acq_time_str.endswith('PM') and hour != 12:
        hour += 12

    acquisition_time = f"{hour:02d}_{parts[1]}_{parts[2][:-3]}"

    if use_original_filenames:
        folder_name = parent_folder
    else:
        if is_tomography:
            folder_name = f"{alpha_tag}_{acquisition_time}_EELS"
        else:
            folder_name = f"{acquisition_time}_{alpha_tag}_EELS"

    extracted_folder_path = os.path.join(output_directory, 'STEM', 'TIFS_INFO', folder_name)
    ensure_dir(os.path.join(output_directory, 'STEM', 'JPEG'))
    ensure_dir(extracted_folder_path)

    def convert_seconds_to_minutes_and_seconds(seconds):
        minutes = seconds // 60
        rem_seconds = seconds % 60
        return minutes, rem_seconds

    # Plot and save JPEGs for preview, HAADF, and EELS
    try:
        EELS_B = file.getDataset(3)['data']
        titles = ["HAADF", "HAADF_Cropped", "Mean_EELS_A", "Mean_EELS_B"]
        datas = [preview, HAADF, np.mean(EELS_A, axis=0), np.mean(EELS_B, axis=0)]
    except:
        titles = ["HAADF", "HAADF_Cropped", "Mean_EELS_A"]
        datas = [preview, HAADF, np.mean(EELS_A, axis=0)]

    for idx, image_data in enumerate(datas):
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(image_data, cmap='gray')
        ax.set_xticks([])
        ax.set_yticks([])
        if use_original_filenames:
            jpeg_name = f"{parent_folder}_{titles[idx]}_EELS.jpeg"
        else:
            jpeg_name = f"{acquisition_time}_{titles[idx]}_EELS.jpeg"
        plot_JPEG_output_path = os.path.join(output_directory, 'STEM', 'JPEG', jpeg_name)
        plt.savefig(plot_JPEG_output_path, bbox_inches='tight', pad_inches=0)
        plt.close('all')
    n = file.numObjects

    for i in range(n):
        try:
            print(f"Metadata {i}:")
            print(file.getMetadata(i))
        except Exception as e:
            print(f"[warn] getMetadata({i}) failed: {e}")

    try:
        A_start_energy = np.round(tags['.ImageList.4.ImageTags.Elemental Quantification.State.Elemental Parameters.Start Energy'], 1)
        A_end_energy = np.round(tags['.ImageList.4.ImageTags.Elemental Quantification.State.Elemental Parameters.End Energy'], 1)
        A_energy = (A_end_energy <= 5e4)
    except KeyError:
        A_energy = False

    try:
        file_info = f"Microscope: {tags['.ImageList.2.ImageTags.Session Info.Items.3.Value']}\n"
    except KeyError:
        file_info = "Microscope information not found.\n"
    try:
        file_info += f"Original File: {filepath}\n"
    except KeyError:
        file_info += "Original File not found.\n"
    try:
        file_info += f"Acquisition Date: {preview_metadata['DataBar Acquisition Date']}\n"
    except KeyError:
        file_info += "Acquisition Date not found.\n"
    try:
        file_info += f"Acquisition Time: {preview_metadata['DataBar Acquisition Time']}\n"
    except KeyError:
        file_info += "Acquisition Time not found.\n"
    try:
        file_info += f"Signal: {preview_metadata['DataBar Signal Name']}\n"
    except KeyError:
        file_info += "Signal information not found.\n"
    try:
        file_info += f"Magnification: {preview_metadata['Microscope Info Formatted Indicated Mag']}\n"
    except KeyError:
        file_info += "Magnification information not found.\n"
    try:
        file_info += f"Voltage: {preview_metadata['Microscope Info Formatted Voltage']}\n"
    except KeyError:
        file_info += "Voltage information not found.\n"
    try:
        file_info += f"Imaging Mode: {preview_metadata['DataBar Signal Name']}\n"
    except KeyError:
        file_info += "Imaging Mode information not found.\n"
    try:
        file_info += f"Camera Length: {preview_metadata['Microscope Info STEM Camera Length']} mm\n"
    except KeyError:
        file_info += "Camera Length information not found.\n"
    try:
        file_info += f"Pixel Size: {np.array(pixelSize)[0]:.5f} {np.array(pixelUnit)[0]}\n"
    except:
        file_info += "Pixel Size information not found.\n"
    file_info += "\n"
    if alpha_tilt is not None:
        file_info += f"Alpha tilt: {alpha_tilt:.3f} degrees\n"
    try:
        file_info += f'Preview Matrix Size: {np.shape(preview)}\n'
    except:
        file_info += "Preview Matrix Size information not found.\n"
    try:
        file_info += f"Preview FOV: {(np.shape(preview)[0] * np.array(pixelSize)[0]):.5f} {np.array(pixelUnit)[0]} x {(np.shape(preview)[0] * np.array(pixelSize)[0]):.5f} {np.array(pixelUnit)[0]}\n"
    except:
        file_info += "Preview FOV information not found.\n"
    file_info += "\n"
    try:
        file_info += f"EELS Pixel Size: {str(round((tags['.ImageList.3.ImageData.Calibrations.Dimension.1.Scale']), 6))} {tags['.ImageList.3.ImageData.Calibrations.Dimension.1.Units']}\n"
    except:
        file_info += "Pixel Size information not found.\n"
    try:
        file_info += f'Cropped HAADF Matrix Size: {np.shape(HAADF)}\n'
    except:
        file_info += "Cropped HAADF Matrix Size information not found.\n"
    try:
        file_info += f"Cropped HAADF FOV: {str(round(np.shape(HAADF)[0] * (tags['.ImageList.3.ImageData.Calibrations.Dimension.1.Scale']), 6))} {tags['.ImageList.3.ImageData.Calibrations.Dimension.1.Units']} x {str(round(np.shape(HAADF)[1] * (tags['.ImageList.3.ImageData.Calibrations.Dimension.1.Scale']), 6))} {tags['.ImageList.3.ImageData.Calibrations.Dimension.1.Units']}\n"
    except:
        file_info += "Cropped HAADF FOV information not found.\n"
    file_info += "\n"
    try:
        file_info += f"Dispersion: {(EELS_A_metadata['Calibrations Dimension 3 Scale']):.2f} {EELS_A_metadata['Calibrations Dimension 3 Units']}\n"
    except KeyError:
        file_info += "Dispersion information not found.\n"
    try:
        file_info += f"CCD Pixel Size: {EELS_A_metadata['Acquisition Device CCD Pixel Size (um)']} um\n"
    except KeyError:
        file_info += "CCD Pixel Size information not found.\n"
    try:
        file_info += f"Acquisition Device Name: {EELS_A_metadata['Acquisition Device Name']}\n"
    except KeyError:
        file_info += "Acquisition Device Name information not found.\n"
    try:
        file_info += f"Acquisition Device Model: {tags['.ImageList.4.ImageTags.EELS Spectrometer.Instrument name']}\n"
    except KeyError:
        file_info += "Acquisition Device Model information not found.\n"
    try:
        file_info += f"Acquisition Device Temperature: {np.round(EELS_A_metadata['Acquisition Device Temperature (C)'], 2)} C\n"
    except KeyError:
        file_info += "Acquisition Device Temperature information not found.\n"
    try:
        file_info += f"Collection Semi-Angle: {EELS_A_metadata['EELS Experimental Conditions Collection semi-angle (mrad)']} mrad\n"
    except KeyError:
        file_info += "Collection Semi-Angle information not found.\n"
    try:
        file_info += f"Convergence Semi-Angle: {EELS_A_metadata['EELS Experimental Conditions Convergence semi-angle (mrad)']} mrad\n"
    except KeyError:
        file_info += "Convergence Semi-Angle information not found.\n"
    try:
        file_info += f"Pixel Time: {tags['.ImageList.3.ImageTags.SI.Acquisition.Pixel time (s)']} s\n"
    except KeyError:
        file_info += "Pixel Time not found.\n"
    try:
        minutes, seconds = convert_seconds_to_minutes_and_seconds(np.shape(HAADF)[0] * np.shape(HAADF)[1] * (tags['.ImageList.3.ImageTags.SI.Acquisition.Pixel time (s)']))
        file_info += f"Total EELS Acquisition Time: {minutes} min and {np.round(seconds)} s\n"
    except KeyError:
        file_info += "Total EELS Acquisition Time not found.\n"
    file_info += "\n"
    try:
        file_info += f"Acquisition Exposure A: {round(EELS_A_metadata['EELS Acquisition Exposure (s)'], 5)} s\n"
    except KeyError:
        file_info += "Acquisition Exposure A information not found.\n"
    try:
        file_info += f"EELS A Size: {np.shape(EELS_A)}\n"
    except:
        file_info += "EELS A Size information not found.\n"
    if not A_energy:
        file_info += "Start and end A energy information not found.\n"
    else:
        file_info += f"A Energy Range: {A_start_energy} to {A_end_energy} eV\n"
    file_info += "\n"
    if 'EELS_B' in locals():
        EELS_B_metadata = file.getMetadata(3)
        try:
            B_start_energy = np.round(tags['.ImageList.5.ImageTags.Elemental Quantification.State.Elemental Parameters.Start Energy'], 1)
            B_end_energy = np.round(tags['.ImageList.5.ImageTags.Elemental Quantification.State.Elemental Parameters.End Energy'], 1)
            B_energy = (B_end_energy <= 5e4)
        except KeyError:
            B_energy = False
        try:
            file_info += f"Acquisition Exposure B: {np.round(EELS_B_metadata['EELS Acquisition Exposure (s)'], 4)} s\n"
        except KeyError:
            file_info += "Acquisition Exposure B information not found.\n"
        try:
            file_info += f"EELS B Loss Size: {np.shape(EELS_B)}\n"
        except:
            file_info += "EELS B Loss Size information not found.\n"
        if not B_energy:
            file_info += "Start and end B energy information not found.\n"
        else:
            file_info += f"B Loss Energy Range: {B_start_energy} to {B_end_energy} eV\n"
        output_path = os.path.join(extracted_folder_path, 'EELS_B.tif')
        imwrite(output_path, EELS_B.astype(np.float32))
        if B_energy:
            EELS_B_avg = EELS_B.mean(axis=(1, 2))
            B_x_axis = np.linspace(B_start_energy, B_end_energy, len(EELS_B_avg))
            plt.plot(B_x_axis, EELS_B_avg)
            plt.title("EELS_B")
            plt.xlabel("Energy")
            plt.ylabel("Average Value")
            plt.xlim(max(B_start_energy, 0), B_end_energy)
            plt.ylim(0, np.max(EELS_B_avg))
            plt.gca().yaxis.set_visible(False)
            plt.xticks([max(B_start_energy, 0), B_end_energy])
            plt.tight_layout()
            plt.savefig(os.path.join(extracted_folder_path, 'EELS_B.jpeg'))
            plt.close('all')
        else:
            print(f'For {extracted_folder_path} B Energy Range not defined')

    output_path = os.path.join(extracted_folder_path, 'EELS_A.tif')
    imwrite(output_path, EELS_A.astype(np.float32))
    output_path = os.path.join(extracted_folder_path, 'HAADF_Cropped.tif')
    imwrite(output_path, HAADF.astype(np.float32))
    output_path = os.path.join(extracted_folder_path, 'HAADF.tif')
    imwrite(output_path, preview.astype(np.float32))

    if A_energy:
        EELS_A_avg = EELS_A.mean(axis=(1, 2))
        A_x_axis = np.linspace(A_start_energy, A_end_energy, len(EELS_A_avg))
        start_idx = np.where(A_x_axis >= max(A_start_energy, 50))[0][0]
        end_idx = np.where(A_x_axis <= A_end_energy)[0][-1]
        max_val = np.max(EELS_A_avg[start_idx:end_idx + 1])
        plt.figure(figsize=(10, 8))
        plt.plot(A_x_axis, EELS_A_avg)
        plt.title("EELS_A")
        plt.xlabel("Energy")
        plt.ylabel("Average Value")
        plt.xlim(max(A_start_energy, 50), A_end_energy)
        plt.ylim(0, max_val)
        plt.gca().yaxis.set_visible(False)
        plt.xticks([max(A_start_energy, 50), A_end_energy])
        plt.tight_layout()
        plt.savefig(os.path.join(extracted_folder_path, 'EELS_A.jpeg'))
        plt.close('all')
    else:
        print(f'For {extracted_folder_path} A Energy Range not defined')

    txt_output_path = os.path.join(extracted_folder_path, 'info.txt')
    with open(txt_output_path, 'w') as f:
        f.write(file_info)
    plt.close('all')


def process_empad_acquisitions(root_dir, output_directory):
    global use_original_filenames

    metadata_log = []

    def run_empad_processing(dirpath, state):
        base_dirname = os.path.basename(os.path.normpath(dirpath))
        raw_file_candidates = [f for f in os.listdir(dirpath) if f.lower().endswith('.raw')]
        raw_file = None
        raw_dims = None

        for candidate in raw_file_candidates:
            match = re.search(r'x(\d+)_y(\d+)', candidate)
            if match:
                raw_file = candidate
                raw_dims = (int(match.group(1)), int(match.group(2)))
                break

        if not raw_dims:
            folder_name = base_dirname
            match = re.search(r'_(\d+)x(\d+)', folder_name)
            if match:
                raw_dims = (int(match.group(1)), int(match.group(2)))

        xml_candidates = [f for f in os.listdir(dirpath) if f.lower().endswith(".xml")]
        if not xml_candidates:
            print(f"No XML file found in: {dirpath}")
            return
        xml_file = os.path.join(dirpath, xml_candidates[0])

        def parse_metadata_and_get_txt_name(xml_path):
            try:
                tree = ET.parse(xml_path)
                root = tree.getroot()

                def find_timestamp_element(elem):
                    if elem.tag == "timestamp" and "timestamp" in elem.attrib:
                        return elem
                    for child in elem:
                        found = find_timestamp_element(child)
                        if found is not None:
                            return found
                    return None

                def find_background_image_element(elem):
                    if elem.tag == "background_image" and "timestamp" in elem.attrib:
                        return elem
                    for child in elem:
                        found = find_background_image_element(child)
                        if found is not None:
                            return found
                    return None

                def extract_value_by_tag(root, path_list):
                    for elem in root.iter(path_list[0]):
                        for tag in path_list[1:]:
                            elem = elem.find(tag)
                            if elem is None:
                                return None
                        return elem.text
                    return None

                timestamp_elem = find_timestamp_element(root)
                background_elem = find_background_image_element(root)

                dt_est = None
                fov_x_nm = None
                fov_y_nm = None
                matrix_dim = (None, None)

                folder_name_inner = os.path.basename(os.path.normpath(dirpath))
                output_txt_content = f"Original Folder Name: {folder_name_inner}\n"
                background_date = background_time = None

                if timestamp_elem is not None and not use_original_filenames:
                    timestamp_val = float(timestamp_elem.attrib["timestamp"])
                    dt_utc = datetime.datetime.fromtimestamp(timestamp_val, tz=datetime.UTC)
                    dt_est = dt_utc - datetime.timedelta(hours=10)
                    date_variable = dt_est.strftime("%Y-%m-%d")
                    time_variable = dt_est.strftime("%H:%M:%S %Z")
                    output_txt_content += f"Acquisition Date: {date_variable}\n"
                    output_txt_content += f"Acquisition Time: {time_variable}\n"

                    if background_elem is not None:
                        background_val = float(background_elem.attrib["timestamp"])
                        background_dt_utc = datetime.datetime.fromtimestamp(background_val, tz=datetime.UTC)
                        background_dt_est = background_dt_utc - datetime.timedelta(hours=10)
                        background_date = background_dt_est.strftime("%Y-%m-%d")
                        background_time = background_dt_est.strftime("%H:%M:%S %Z")
                        output_txt_content += f"Background image date: {background_date}\n"
                        output_txt_content += f"Background image time: {background_time}\n"
                    else:
                        output_txt_content += "No <background_image> element with 'timestamp' found.\n"
                else:
                    output_txt_content += "Timestamp naming disabled or <timestamp> not found.\n"

                spot_size = extract_value_by_tag(root, ["iom_measurements", "spot_size_index"])
                fov_x_m = extract_value_by_tag(root, ["iom_measurements", "full_scan_field_of_view", "x"])
                fov_y_m = extract_value_by_tag(root, ["iom_measurements", "full_scan_field_of_view", "y"])
                cam_length_m = extract_value_by_tag(root, ["iom_measurements", "nominal_camera_length"])
                voltage_eV = extract_value_by_tag(root, ["iom_measurements", "high_voltage"])

                raw_file_elem = root.find(".//raw_file")
                if raw_file_elem is not None and 'filename' in raw_file_elem.attrib:
                    fname = raw_file_elem.attrib['filename']
                    match = re.search(r'x(\d+)_y(\d+)', fname)
                    if match:
                        matrix_dim = (int(match.group(1)), int(match.group(2)))
                        output_txt_content += f"Matrix dimensions: {matrix_dim}\n"
                if fov_x_m and fov_y_m:
                    fov_x_nm = float(fov_x_m) * 1e9
                    fov_y_nm = float(fov_y_m) * 1e9
                    pixel_size_x_nm = fov_x_nm / matrix_dim[0]
                    pixel_size_y_nm = fov_y_nm / matrix_dim[1]
                    output_txt_content += f"Full scan field of view: {fov_x_nm:.2f} × {fov_y_nm:.2f} nm\n"
                    output_txt_content += f"Pixel size: {pixel_size_x_nm:.2f} × {pixel_size_y_nm:.2f} nm\n"

                if cam_length_m:
                    cam_length_mm = float(cam_length_m) * 1e3
                    output_txt_content += f"Camera length (mm): {cam_length_mm:.2f}\n"
                if voltage_eV:
                    voltage_kV = float(voltage_eV) / 1000
                    output_txt_content += f"Voltage (kV): {voltage_kV:.2f}\n"
                if spot_size:
                    output_txt_content += f"Spot size index: {spot_size}\n"

                # Extract dwell time and current from folder name or state
                dwell_match = re.search(r'_([0-9\.]+)ms', dirpath)
                current_match = re.search(r'_([0-9\.]+)pA', dirpath)

                if dwell_match:
                    dwell_time_ms = float(dwell_match.group(1))
                    state["last_dwell_time_ms"] = dwell_time_ms
                else:
                    dwell_time_ms = state["last_dwell_time_ms"]
                    if dwell_time_ms is None:
                        dwell_time_ms = 1.0
                        print(f"[Default] No previous dwell time found. Using 1.0 ms")

                if current_match:
                    current_pA = float(current_match.group(1))
                    state["last_current_pA"] = current_pA
                else:
                    current_pA = state["last_current_pA"]
                    if current_pA is None:
                        print(f"[Warning] No previous current value found. Current remains None.")

                num_pixels = matrix_dim[0] * matrix_dim[1] if matrix_dim[0] and matrix_dim[1] else 0
                if dwell_time_ms is not None and current_pA is not None and num_pixels > 0:
                    ideal_time_sec = dwell_time_ms * num_pixels / 1000.0
                    offset_time_sec = 0.00087 * num_pixels
                    total_time_sec = ideal_time_sec + offset_time_sec
                    e_per_coulomb = 6.241e18
                    current_amp = current_pA * 1e-12
                    total_coulombs = current_amp * total_time_sec
                    total_electrons = total_coulombs * e_per_coulomb
                    fov_area_nm2 = fov_x_nm * fov_y_nm
                    electron_fluence = total_electrons / fov_area_nm2 if fov_area_nm2 else 0.0
                else:
                    ideal_time_sec = offset_time_sec = total_time_sec = total_electrons = electron_fluence = 0.0

                output_txt_content += f"Dwell time (ms): {dwell_time_ms}\n"
                output_txt_content += f"Current (pA): {current_pA}\n"
                output_txt_content += f"Number of pixels: {num_pixels}\n"
                output_txt_content += f"Ideal time (s): {ideal_time_sec:.6f}\n"
                output_txt_content += f"Offset time (s): {offset_time_sec:.6f}\n"
                output_txt_content += f"Total time (s): {total_time_sec:.6f}\n"
                output_txt_content += f"Total electrons: {total_electrons:.2e}\n"
                output_txt_content += f"Electron fluence (e-/nm²): {electron_fluence:.2e}\n"

                if not use_original_filenames and dt_est and fov_x_nm and fov_y_nm:
                    formatted_time = dt_est.strftime("%H_%M_%S")
                    fov_str = f"FOV_{fov_x_nm:.2f}X{fov_y_nm:.2f}nm"
                    filename = f"{formatted_time}_{fov_str}_info.txt"
                    prefix = f"{formatted_time}_{fov_str}"
                else:
                    filename = f"{folder_name_inner}_info.txt"
                    prefix = folder_name_inner

                return {
                    "prefix": prefix,
                    "metadata_filename": filename,
                    "output_txt_content": output_txt_content,
                    "timestamp": float(timestamp_elem.attrib["timestamp"]) if timestamp_elem is not None else float('inf')
                }

            except Exception as e:
                print("Metadata extraction failed:", e)
                return None

        result = parse_metadata_and_get_txt_name(xml_file)
        if not result:
            print(f"Skipping {dirpath} due to metadata parse failure.")
            return

        metadata_dict = {
            "folder": result["prefix"],
            "timestamp": result.get("timestamp", float('inf'))
        }

        for line in io.StringIO(result["output_txt_content"]):
            line = line.strip()
            if ':' not in line:
                continue
            key, val = map(str.strip, line.split(':', 1))
            metadata_dict[key] = val
        metadata_log.append(metadata_dict)

        prefix = result["prefix"]
        metadata_filename = result["metadata_filename"]
        output_txt_content = result["output_txt_content"]

        jpeg_dir = os.path.join(output_directory, "4D_STEM", "JPEG", prefix)
        tif_dir  = os.path.join(output_directory, "4D_STEM", "TIFS_INFO", prefix)

        os.makedirs(jpeg_dir, exist_ok=True)
        os.makedirs(tif_dir, exist_ok=True)

        txt_output_path = os.path.join(tif_dir, metadata_filename)
        with open(txt_output_path, "w") as f:
            f.write(output_txt_content)

        if not raw_file:
            print(f"No .raw file found in {dirpath}. Skipping.")
            return
        datacube = empad_reader.read_empad(os.path.join(dirpath, raw_file))

        tif_files = [f for f in os.listdir(dirpath) if f.lower().endswith('.tif')]

        for tif_file in tif_files:
            tif_path = os.path.join(dirpath, tif_file)
            base_name = os.path.splitext(tif_file)[0]

            if use_original_filenames:
                new_base_name = base_name
            else:
                new_base_name = f"{prefix}_{base_name}"
            new_tif_filename = f"{new_base_name}.tif"
            new_jpeg_filename = f"{new_base_name}.jpg"

            new_tif_path = os.path.join(tif_dir, new_tif_filename)
            if not os.path.exists(new_tif_path):
                shutil.copy2(tif_path, new_tif_path)
            else:
                print(f"⚠️ TIFF file {new_tif_path} already exists. Skipping copy.")

            img = Image.open(new_tif_path).convert("L")
            img_array = np.array(img)
            fig, ax = plt.subplots()
            ax.imshow(img_array, cmap='gray')
            ax.axis('off')
            jpeg_path = os.path.join(jpeg_dir, new_jpeg_filename)
            fig.savefig(jpeg_path, dpi=300, bbox_inches='tight', pad_inches=0, format='jpg')
            plt.close(fig)

            if use_original_filenames:
                per_image_txt = f"{new_base_name}_info.txt"
                per_image_txt_path = os.path.join(tif_dir, per_image_txt)
                with open(per_image_txt_path, "w") as f:
                    f.write(output_txt_content)

        datacube.filter_hot_pixels(thresh=8)

        dp_mean = datacube.get_dp_mean()
        fig, ax = show(dp_mean, scaling='log', scalebar=False, show_cbar=False, returnfig=True)
        ax.set_axis_off()
        dp_mean_jpeg = os.path.join(jpeg_dir, f'{prefix}_dp_mean.jpg')
        fig.savefig(dp_mean_jpeg, dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close(fig)
        imwrite(os.path.join(tif_dir, f'{prefix}_dp_mean.tif'), np.array(dp_mean.data).astype(np.float32))

        dp_max = datacube.get_dp_max()
        fig, ax = show(dp_max, scaling='log', scalebar=False, show_cbar=False, returnfig=True)
        ax.set_axis_off()
        dp_max_jpeg = os.path.join(jpeg_dir, f'{prefix}_dp_max.jpg')
        fig.savefig(dp_max_jpeg, dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close(fig)
        imwrite(os.path.join(tif_dir, f'{prefix}_dp_max.tif'), np.array(dp_max.data).astype(np.float32))

        center = (64, 64)
        radius = 12

        datacube.position_detector(
            data=dp_max,
            mode='circle',
            geometry=(center, radius),
        )
        datacube.get_virtual_image(
            mode='circle',
            geometry=(center, radius),
            name='bright_field',
        )

        fig, ax = show(datacube.tree('bright_field'), scalebar=False, show_cbar=False, returnfig=True)
        ax.set_axis_off()
        bf_jpeg = os.path.join(jpeg_dir, f'{prefix}_bright_field.jpg')
        fig.savefig(bf_jpeg, dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close(fig)

        bright_field_data = datacube.tree('bright_field').data
        imwrite(os.path.join(tif_dir, f'{prefix}_bright_field.tif'), np.array(bright_field_data.data).astype(np.float32))

        probe_semiangle, probe_qx0, probe_qy0 = datacube.get_probe_size(dp_mean.data)
        center = (probe_qx0, probe_qy0)
        r_inner = probe_semiangle * 3
        r_outer = probe_semiangle * 6
        radii = (r_inner, r_outer)

        datacube.position_detector(
            mode='annular',
            geometry=(center, radii),
        )
        datacube.get_virtual_image(
            mode='annulus',
            geometry=(center, radii),
            name='annular_dark_field'
        )

        fig, ax = show(datacube.tree('annular_dark_field'), scalebar=False, show_cbar=False, returnfig=True)
        ax.set_axis_off()
        print('prefix is:', prefix)
        adf_jpeg = os.path.join(jpeg_dir, f'{prefix}_annular_dark_field.jpg')
        fig.savefig(adf_jpeg, dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close(fig)

        adf_data = datacube.tree('annular_dark_field').data
        imwrite(os.path.join(tif_dir, f'{prefix}_annular_dark_field.tif'), np.array(adf_data.data).astype(np.float32))

        h5_filename = f"{prefix}_processed.h5"
        filepath_save = os.path.join(tif_dir, h5_filename)

        py4DSTEM.save(
            filepath_save,
            datacube,
            tree=None,
            mode='o'
        )

        raw_file_path = os.path.join(dirpath, raw_file)
        if os.path.exists(raw_file_path):
            shutil.move(raw_file_path, os.path.join(tif_dir, os.path.basename(raw_file_path)))
        if os.path.exists(xml_file):
            shutil.move(xml_file, os.path.join(tif_dir, os.path.basename(xml_file)))

    def get_timestamp_from_xml(dirpath):
        xml_candidates = [f for f in os.listdir(dirpath) if f.lower().endswith(".xml")]
        if not xml_candidates:
            return float('inf')
        xml_path = os.path.join(dirpath, xml_candidates[0])
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            def find_timestamp_element(elem):
                if elem.tag == "timestamp" and "timestamp" in elem.attrib:
                    return elem
                for child in elem:
                    found = find_timestamp_element(child)
                    if found is not None:
                        return found
                return None
            timestamp_elem = find_timestamp_element(root)
            if timestamp_elem is not None:
                return float(timestamp_elem.attrib["timestamp"])
        except Exception as e:
            print(f"Warning: Couldn't parse XML timestamp for {dirpath}: {e}")
        return float('inf')

    subdirs = []
    for dirpath, dirnames, _ in os.walk(root_dir):
        depth = dirpath.count(os.sep) - root_dir.count(os.sep)
        if depth > 1:
            continue
        for d in dirnames:
            full = os.path.join(dirpath, d)
            if os.path.isdir(full):
                subdirs.append(full)
        if depth == 1:
            dirnames[:] = []

    print("\nOriginal order (unsorted):")
    unsorted_info = []
    for d in subdirs:
        ts = get_timestamp_from_xml(d)
        dt = datetime.datetime.fromtimestamp(ts, tz=datetime.UTC) - datetime.timedelta(hours=10) if ts != float('inf') else None
        ts_str = dt.strftime("%Y-%m-%d %H:%M:%S EST") if dt else "Unknown timestamp"
        print(f" - {os.path.basename(d)} | {ts_str}")
        unsorted_info.append((d, ts))

    sorted_info = sorted(unsorted_info, key=lambda x: x[1])
    subdirs = [x[0] for x in sorted_info]

    print("\nSorted order (by timestamp):")
    for d, ts in sorted_info:
        dt = datetime.datetime.fromtimestamp(ts, tz=datetime.UTC) - datetime.timedelta(hours=10) if ts != float('inf') else None
        ts_str = dt.strftime("%Y-%m-%d %H:%M:%S EST") if dt else "Unknown timestamp"
        print(f" - {os.path.basename(d)} | {ts_str}")

    processing_state = {
        "last_dwell_time_ms": None,
        "last_current_pA": None
    }

    for dirpath in subdirs:
        try:
            ts = get_timestamp_from_xml(dirpath)
            if ts != float('inf'):
                dt_utc = datetime.datetime.fromtimestamp(ts, tz=datetime.UTC)
                dt_est = dt_utc - datetime.timedelta(hours=10)
                timestamp_str = dt_est.strftime("%Y-%m-%d %H:%M:%S EST")
            else:
                timestamp_str = "Unknown timestamp"
            print(f"\nProcessing: {dirpath} | Timestamp: {timestamp_str}")
            run_empad_processing(dirpath, processing_state)
        except Exception as e:
            print(f"Failed to process {dirpath}: {e}")

    entries = []
    jpeg_root_dir = os.path.join(output_directory, "4D_STEM", "JPEG")
    if not os.path.exists(jpeg_root_dir):
        print("⚠️ No EMPAD JPEG folder found — skipping summary plot and metadata CSV.")
        return

    for subdir in sorted(os.listdir(jpeg_root_dir)):
        full_path = os.path.join(jpeg_root_dir, subdir)
        if os.path.isdir(full_path):
            dp_matches = glob.glob(os.path.join(full_path, "*_dp_max.jpg"))
            adf_matches = glob.glob(os.path.join(full_path, "*_annular_dark_field.jpg"))

            if dp_matches and adf_matches:
                dp_path = dp_matches[0]
                adf_path = adf_matches[0]
                label = os.path.basename(dp_path).replace("_dp_max.jpg", "")
                entries.append((label, dp_path, adf_path))

    def extract_timestamp_from_metadata(label):
        for item in metadata_log:
            if item.get("folder") == label:
                return item.get("timestamp", float('inf'))
        return float('inf')

    if not entries:
        print("⚠️ No valid EMPAD JPEG entries found for summary plot. Skipping.")
    else:
        entries.sort(key=lambda x: extract_timestamp_from_metadata(x[0]))

    chunk_size = 60
    num_chunks = math.ceil(len(entries) / chunk_size)

    for chunk_idx in range(num_chunks):
        chunk_entries = entries[chunk_idx * chunk_size : (chunk_idx + 1) * chunk_size]
        n = len(chunk_entries)
        cols = 2
        rows = n
        fig, axs = plt.subplots(rows, cols, figsize=(6 * cols, 3 * rows))

        if n == 1:
            axs = np.array([[axs[0], axs[1]]])
        elif rows == 1:
            axs = axs.reshape((1, 2))
        else:
            axs = np.array(axs).reshape((rows, cols))

        for idx, (label, dp_path, adf_path) in enumerate(chunk_entries):
            try:
                dp_img = Image.open(dp_path)
                adf_img = Image.open(adf_path)
            except Exception as e:
                print(f"Skipping {label} due to image read error: {e}")
                continue

            axs[idx][0].imshow(dp_img, cmap='gray')
            axs[idx][0].set_title(f"{label} - DP Max", fontsize=10)
            axs[idx][0].axis('off')

            axs[idx][1].imshow(adf_img, cmap='gray')
            axs[idx][1].set_title(f"{label} - ADF", fontsize=10)
            axs[idx][1].axis('off')

        plt.tight_layout()
        summary_path = os.path.join(jpeg_root_dir, f"summary_dp_max_adf_{chunk_idx+1:02d}.jpg")
        plt.savefig(summary_path, dpi=300)
        plt.close(fig)
        print(f"✅ Saved summary chunk {chunk_idx+1} to: {summary_path}")

        csv_output_path = os.path.join(jpeg_root_dir, "all_metadata.csv")
        if metadata_log:
            keys = metadata_log[0].keys()
            with open(csv_output_path, 'w', newline='') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=keys)
                writer.writeheader()
                writer.writerows(metadata_log)
            print(f"✅ Saved metadata summary CSV to: {csv_output_path}")
        else:
            print("⚠️ No metadata was logged — CSV not created.")


if __name__ == "__main__":
    process_files()