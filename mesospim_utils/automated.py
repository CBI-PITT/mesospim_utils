import typer
from pathlib import Path
from typing import Annotated
import subprocess
import shutil
from xml.etree import ElementTree as ET

from numpy.f2py.auxfuncs import throw_error

from constants import UV_PYTHON_PREFIX, LOCATION_OF_MESOSPIM_UTILS_INSTALL, ALIGNMENT_DIRECTORY, LOCATION_PYIMARISWRITER_ENV
from constants import (
    BIGSTITCHER_LINK_RELATIVE,
    BIGSTITCHER_LINK_ABSOLUTE,
    BIGSTITCHER_ICP_MAXIMUM_ERROR,
    BIGSTITCHER_ICP_LAMBDA,
    BIGSTITCHER_CHROMATIC_CORRECTION,
)
from metadata import (
    collect_all_metadata,
    get_first_entry,
    affine_microns_to_translation_zyx,
    get_entry_for_file_name
)
from slurm import (
    basicpy_dir,
    decon_dir,
    gain_correction_dir,
    wrap_slurm,
    submit_array,
    get_slurm_log_location,
    set_super_nice
)
from utils import ensure_path, common_prefix, strip_after
from bigstitcher import (does_dir_contain_bigstitcher_metadata,
                         get_bigstitcher_omezarr_alignment_marco,
                         make_bigstitcher_slurm_dir_and_macro,
                         adjust_scale_in_bigstitcher_produced_ome_zarr,
                         apply_self_calibration_guard,
                         get_ome_zarr_directory_from_xml,
                         get_reference_multiscale_tile_path,
                         get_bigstitcher_fused_output_path,
                         get_bigstitcher_tiff_series_output_path,
                         get_missing_tiff_planes_by_channel,
                         is_bigstitcher_tiff_series_complete,
                         is_tiff_generation_log_successful,
                         mesospim_metadata_to_bigstitcher_xml,
                         should_skip_bigstitcher_run)
from omezarr import OmeZarrV2Multiscale


mesospim_root_application = f'{UV_PYTHON_PREFIX} -u {LOCATION_OF_MESOSPIM_UTILS_INSTALL}'

app = typer.Typer()


def shell_double_quote(value: str | Path) -> str:
    value = str(value)
    return '"' + value.replace('\\', '\\\\').replace('"', '\\"') + '"'


def get_pyimariswriter_root_application(converter_script: Path | None = None) -> str:
    pyimaris_python = LOCATION_PYIMARISWRITER_ENV
    if converter_script is None:
        converter_script = LOCATION_OF_MESOSPIM_UTILS_INSTALL / 'omezarr_to_ims.py'

    cmd = f'PYIW_PYTHON={shell_double_quote(pyimaris_python)}; '
    cmd += 'PYIW_ENV_ROOT="$(dirname \"$(dirname \"$PYIW_PYTHON\")\")"; '
    cmd += 'PYIW_SITE_PACKAGES="$("$PYIW_PYTHON" -c "import sysconfig; print(sysconfig.get_paths()[\\"purelib\\"])")"; '
    cmd += 'export LD_LIBRARY_PATH="$PYIW_SITE_PACKAGES/PyImarisWriter:$PYIW_ENV_ROOT/lib:${LD_LIBRARY_PATH:-}"; '
    cmd += 'export MESOSPIM_PYIW_SITE_PACKAGES="$PYIW_SITE_PACKAGES"; '
    cmd += f'{UV_PYTHON_PREFIX} -u {shell_double_quote(converter_script)}'
    return cmd


def get_ims_channel_names_and_colors(metadata_by_channel: dict) -> tuple[list[str], list[tuple[float, float, float]]]:
    channel_names = []
    channel_colors = []

    for channel_key, channel_data in metadata_by_channel.items():
        first_tile = channel_data[0]
        channel_name = str(first_tile.get('channel_label', channel_key))

        channel_names.append(channel_name)
        channel_colors.append(tuple(first_tile.get('rgb_representation', (0.5, 0.5, 0.5))))

    return channel_names, channel_colors


def get_omezarr_output_directory_for_btf_conversion(dir_loc: Path, file_type: str = '.btf') -> Path:
    dir_loc = ensure_path(dir_loc)
    btf_file_list = list(dir_loc.glob(f'*{file_type}'))

    if len(btf_file_list) == 0:
        raise FileNotFoundError(f'No files found in {dir_loc} with file type {file_type}')

    prefix = common_prefix([f.name for f in btf_file_list])

    if prefix:
        prefix = strip_after(prefix, '_max')
    else:
        prefix = btf_file_list[0].name

    return dir_loc / 'ome_zarr' / f'{prefix}.ome.zarr'


def find_omezarr_tile_collection(dir_loc: Path) -> Path | None:
    '''
    Return the top-level directory that holds tile OME-Zarr datasets for an
    acquisition written directly as OME-Zarr (no BigStitcher XML yet), e.g.:
      {acquisition}/{collection}.ome.zarr/{tile}.ome.zarr
    Returns None when no such collection is found.
    '''
    dir_loc = ensure_path(dir_loc)
    for candidate in sorted(dir_loc.glob('*.ome.zarr')):
        if candidate.is_dir() and any(candidate.glob('*.ome.zarr')):
            return candidate
    return None


def queue_bigstitcher_xml(dir_loc: Path, collection_dir: Path, after_job_number: int = None, supernice: bool = False):
    from constants import SLURM_PARAMETERS_FOR_DEPENDENCIES

    dir_loc = ensure_path(dir_loc)
    collection_dir = ensure_path(collection_dir)
    metadata_by_channel = collect_all_metadata(collection_dir)
    first_metadata_entry = get_first_entry(metadata_by_channel)
    username = first_metadata_entry.get('username', "")
    slurm_log_dir = get_slurm_log_location(dir_loc)

    xml_file_name = Path(collection_dir.as_posix() + '.xml')
    cmd = f'{mesospim_root_application}/bigstitcher.py mesospim-metadata-to-bigstitcher-xml'
    cmd += f' "{xml_file_name}"'
    cmd += f' --different-relative-zarr-path "{collection_dir.name}"'
    cmd += f' --modify-filename-in-xml .ome.zarr'

    return wrap_slurm(
        cmd,
        SLURM_PARAMETERS_FOR_DEPENDENCIES,
        slurm_log_dir,
        after_slurm_jobs=[after_job_number] if after_job_number else None,
        username=username,
        log_suffix='make_bigstitcher_xml',
    )


def queue_bigstitcher_alignment(dir_loc: Path, collection_dir: Path, final_file_type: str, ims_resolution_level: int = 0, after_job_number: int = None, supernice: bool = False, interest_points: bool = True):
    from constants import SLURM_PARAMETERS_FOR_BIGSTITCHER

    if final_file_type.lower() in {'ims', 'tiff'}:
        fused_file_type = 'omezarr'
    else:
        fused_file_type = final_file_type

    metadata_by_channel = collect_all_metadata(collection_dir)
    first_metadata_entry = get_first_entry(metadata_by_channel)
    username = first_metadata_entry.get('username', "")
    slurm_log_dir = get_slurm_log_location(dir_loc)

    cmd = f'{mesospim_root_application}/automated.py big-stitcher-align'
    cmd += f' {collection_dir.parent}'
    cmd += f' --fused-file-type {fused_file_type} --final-file-type {final_file_type}'
    cmd += f' --ims-resolution-level {ims_resolution_level}'
    if supernice:
        cmd += ' --supernice'
    if not interest_points:
        cmd += ' --no-interest-points'

    return wrap_slurm(
        cmd,
        SLURM_PARAMETERS_FOR_BIGSTITCHER,
        slurm_log_dir,
        after_slurm_jobs=[after_job_number] if after_job_number else None,
        username=username,
        log_suffix='queue_bigstitcher',
    )

@app.command()
def automated_method_slurm(dir_loc: Path,
                           # Input options: None, .ome.zarr, .btf. If None, will auto-detect based on contents of dir_loc
                           file_type: Annotated[str,typer.Option(help="Input file type: .ome.zarr, .btf. Default is automatically detected")]=None,

                           # Final output options: omezarr, hdf5, ims, tiff
                           final_file_type: Annotated[str,typer.Option(help="Bigstitcher compatible output file format: omezarr, hdf5, ims, tiff")]='omezarr',

                           # Deconvolution Options: if decon==True, refractive_index is found in metadata or must be provided. No RI means no decon
                           decon: Annotated[bool,typer.Option(help="Deconvolution will proceed if refractive index is discovered in the metadata or provided manually")]=True,
                           objective: Annotated[str,typer.Option(help="Name of the microscope objective profile to use for deconvolution PSF parameters")]=None,
                           refractive_index: Annotated[float,typer.Option(help="Is discovered automatically in the metadata but can be provided manually")]=None,
                           iterations: Annotated[int,typer.Option(help="Deconvolution iterations")]=20,
                           frames_per_chunk: Annotated[int,typer.Option(help="How many z-planes are deconvolved at once. Best to let this be automatically determined")]=None,
                           num_parallel: Annotated[int,typer.Option(help="How many MesoSPIM tiles will be deconvolved in parallel on SLURM")]=None,
                           basicpy: Annotated[bool,typer.Option(help="Run BaSiCPy flat-field correction after deconvolution and before gain correction")]=False,
                           gain_correction: Annotated[bool,typer.Option(help="Run gain correction after deconvolution and BaSiCPy")]=False,
                           ims_resolution_level: Annotated[int,typer.Option(help="OME-Zarr multiscale resolution level to convert when --final-file-type ims or tiff")]=0,
                           supernice: Annotated[bool,typer.Option(help="Submit all downstream slurm jobs will elevated nice value")]=False,
                           interest_points: Annotated[bool,typer.Option(help="Run three interest-point detection and ICP refinement passes after phase-correlation registration")]=True
                           ):
    '''
    Automate the processing of all data in a mesospim directory using SLURM
    The only required argument is the directory location of the mesospim data.
    All other options will be determined automatically by the metadata or have defaults that should work for most use cases.

    This is expected to be run from the commandline on a client of a SLURM cluster with access to the mesospim data directory.
    The SLURM jobs will also run on the cluster and have access to the same data directory.

    Currently, supports data acquired from MesoSPIM in both omezarr and btf formats.
    BTF inputs are converted to tile OME-Zarr before any downstream processing.
    This method will perform deconvolution if RI information is found in the metadata.
    RI can be manually supplied to trigger deconvolution if it is not found in the metadata, or if the user wants to override the metadata information.
    Deconvolution can be skipped entirely by setting decon=False.

    After input normalization to tile OME-Zarr, the optional stage order is:
    deconvolution -> BaSiCPy -> gain correction.

    ** NOTE**
    This script is designed to run quickly, Everything is queued in SLURM.
    SLURM will manage all downstream dependencies.

    Default:
    deconvolution if RI information is found in metadata
    stitching via bigstitcher alignment of omezarr
    fusion of data into a single omezarr file
    '''

    if supernice:
        set_super_nice()

    from constants import SLURM_PARAMETERS_FOR_BIGSTITCHER, SLURM_PARAMETERS_FOR_DEPENDENCIES, SLURM_PARAMETERS_OMEZARR

    dir_loc = ensure_path(dir_loc)

    # Ensure that metadata json is produced which will be used by downstream processes
    metadata_by_channel = collect_all_metadata(dir_loc)
    first_metadata_entry = get_first_entry(metadata_by_channel)
    username = first_metadata_entry.get('username', "")

    if decon and not objective:
        from rl import validate_metadata_objective_parameters

        validate_metadata_objective_parameters(first_metadata_entry)

    if not refractive_index and decon:
        refractive_index = first_metadata_entry.get('refractive_index')

    # Determine file formats relevant for downstream processes based on desired output
    _, final_file_type = get_intermediate_file_type_for_bigstitcher_alignment(final_file_type)

    omezarr_xml = does_dir_contain_bigstitcher_metadata(dir_loc)  # returns path to omezarr xml if found, else None
    omezarr_path = get_ome_zarr_directory_from_xml(omezarr_xml) # returns path to omezarr_data relative to xml, else None
    dir_loc = omezarr_path if omezarr_path else dir_loc # switch to omezarr path if found

    if omezarr_path:
        file_type = '.ome.zarr'
    else:
        requested_type = file_type.lower() if file_type else None
        if requested_type not in (None, '.btf', '.ome.zarr'):
            raise ValueError(f"Unsupported --file-type: '{file_type}'. Supported: .ome.zarr, .btf")

        btf_present = len(tuple(dir_loc.glob('*.btf'))) > 0
        omezarr_collection = find_omezarr_tile_collection(dir_loc)

        if requested_type == '.btf' or (requested_type is None and btf_present):
            if not btf_present:
                raise FileNotFoundError(f"--file-type .btf was requested but no .btf files were found: '{dir_loc}'")
            file_type = '.btf'
        elif omezarr_collection:
            dir_loc = omezarr_collection
            file_type = '.ome.zarr'
        else:
            raise FileNotFoundError(f"Supported file types [.ome.zarr, .btf] were not found: '{dir_loc}'")

    # Create the BigStitcher XML upfront so it exists before any processing starts
    if file_type == '.ome.zarr':
        xml_path = Path(dir_loc.as_posix() + '.xml')
        if not xml_path.exists():
            print(f'Creating BigStitcher XML before processing starts: {xml_path}')
            mesospim_metadata_to_bigstitcher_xml(
                output_xml_path=xml_path,
                different_relative_zarr_path=dir_loc.name,
                modify_filename_in_xml='.ome.zarr',
            )

    job_number = None
    slurm_log_dir = get_slurm_log_location(dir_loc)
    out_dir = dir_loc
    decon_ram_estimate_dir = out_dir

    if file_type == '.btf':
        print('Setting up script to convert BTF tiles to OME-Zarr before downstream processing')
        decon_ram_estimate_dir = dir_loc
        out_dir = get_omezarr_output_directory_for_btf_conversion(dir_loc, file_type=file_type)
        job_number = convert_btf_tiles_to_omezarr_slurm_array(
            dir_loc,
            file_type=file_type,
            queue_alignment=False,
            final_file_type=final_file_type,
            after_slurm_jobs=[job_number] if job_number else None,
            supernice=supernice,
            make_xml=False,
            ims_resolution_level=ims_resolution_level,
        )
        print(f'OME-Zarr conversion process number: {job_number}')
        file_type = '.ome.zarr'
    else:
        decon_ram_estimate_dir = out_dir

    if refractive_index and decon:
        print('Queueing BigStitcher XML generation before DECON so decon workers can clone collection metadata')
        job_number = queue_bigstitcher_xml(dir_loc, out_dir, after_job_number=job_number, supernice=supernice)
        print(f'Queued pre-DECON BigStitcher XML build process number: {job_number}')

        print('Queueing DECON of MesoSPIM tiles on SLURM')
        job_number, out_dir = decon_dir(
            out_dir,
            refractive_index,
            objective=objective,
            file_type=file_type,
            out_file_type='.ome.zarr',
            iterations=iterations,
            frames_per_chunk=frames_per_chunk,
            num_parallel=num_parallel,
            after_slurm_jobs=[job_number] if job_number else None,
            ram_estimate_dir=decon_ram_estimate_dir,
        )
        print((job_number, out_dir))
        file_type = '.ome.zarr'

    if basicpy:
        print('Queueing BaSiCPy preprocessing on SLURM')
        job_number, out_dir = basicpy_dir(out_dir, after_slurm_jobs=[job_number] if job_number else None)
        print((job_number, out_dir))
        file_type = '.ome.zarr'

    if gain_correction:
        print('Queueing gain correction preprocessing on SLURM')
        job_number, out_dir = gain_correction_dir(out_dir, after_slurm_jobs=[job_number] if job_number else None)
        print((job_number, out_dir))
        file_type = '.ome.zarr'

    if file_type == '.ome.zarr':
        print('Setting up script to manage BigStitcher conversions after OME-Zarr preprocessing/deconvolution')
        job_number = queue_bigstitcher_xml(dir_loc, out_dir, after_job_number=job_number, supernice=supernice)
        print(f'Queued BigStitcher XML build process number: {job_number}')
        job_number = queue_bigstitcher_alignment(dir_loc, out_dir, final_file_type, ims_resolution_level=ims_resolution_level, after_job_number=job_number, supernice=supernice, interest_points=interest_points)
        print(f'Dependency process number: {job_number}')


@app.command()
def convert_btf_tiles_to_omezarr_slurm_array(dir_loc: Path, file_type: str='.btf', queue_alignment: bool=True, final_file_type: str='omezarr',
                                 after_slurm_jobs: list[int]=None, supernice: bool=False, make_xml: bool=True, ims_resolution_level: int=0):

    if supernice:
        set_super_nice()

    from constants import SLURM_PARAMETERS_FOR_BIGSTITCHER, SLURM_PARAMETERS_FOR_DEPENDENCIES, SLURM_PARAMETERS_OMEZARR
    import zarr

    btf_file_list = list(dir_loc.glob(f'*{file_type}'))

    if len(btf_file_list) == 0:
        raise FileNotFoundError(f'No files found in {dir_loc} with file type {file_type}')

    output_directory_for_omezarr_collection = get_omezarr_output_directory_for_btf_conversion(dir_loc, file_type=file_type)
    output_directory_for_omezarr_collection.mkdir(parents=True, exist_ok=True)

    # Create ome.zarr group to store all converted btf files in the collection
    zarr.open_group(output_directory_for_omezarr_collection, mode="a", zarr_format=2)

    print(f'Extracting metadata from {dir_loc}')
    metadata_by_channel = collect_all_metadata(dir_loc)
    first_metadata_entry = get_first_entry(metadata_by_channel)
    slurm_log_dir = get_slurm_log_location(dir_loc)

    username = first_metadata_entry.get('username', "")

    voxel_size = first_metadata_entry.get('resolution')  # z,y,x

    output_ome_zarr_list = [f'{output_directory_for_omezarr_collection / btf_file.name}.ome.zarr' for btf_file in btf_file_list]

    cmd_list = []
    for btf_file, output_dir in zip(btf_file_list, output_ome_zarr_list):
        file_metadata = get_entry_for_file_name(metadata_by_channel, btf_file.name)  # extract metadata for this file

        translation = affine_microns_to_translation_zyx(
            file_metadata.get('affine_microns')  # z,y,x
        )

        cmd = f'{mesospim_root_application}/omezarr.py convert-mesospim-btf-to-omezarr'
        cmd += f' "{btf_file}"'
        cmd += f' "{output_dir}"'
        cmd += f' --voxel-size {voxel_size.z} {voxel_size.y} {voxel_size.x}'
        cmd += f' --translation {translation.z} {translation.y} {translation.x}'
        cmd += f' --ome-version 0.4'
        cmd += f' --generate-multiscales'

        cmd_list.append(cmd)

    job_number = submit_array(cmd_list,
                     output_directory_for_omezarr_collection, SLURM_PARAMETERS_OMEZARR,
                     slurm_log_dir,
                     after_slurm_jobs=after_slurm_jobs, username=username, log_suffix=f'convert_btf_to_omezarr'
                               )

    print(f'OME-Zarr Conversion Array Job Number: {job_number}')


    if make_xml or queue_alignment:
        job_number = queue_bigstitcher_xml(dir_loc, output_directory_for_omezarr_collection, after_job_number=job_number, supernice=supernice)
        print(f'Queued BigStitcher XML build process number: {job_number}')

    if queue_alignment:
        # Determine file formats relevant for downstream processes based on desired output
        fused_file_type, final_file_type = get_intermediate_file_type_for_bigstitcher_alignment(final_file_type)
        cmd = f'{mesospim_root_application}/automated.py big-stitcher-align'
        cmd += f' {output_directory_for_omezarr_collection.parent}'
        cmd += f' --fused-file-type {fused_file_type} --final-file-type {final_file_type}'
        cmd += f' --ims-resolution-level {ims_resolution_level}'
        if supernice:
            cmd += f' --supernice'

        job_number = wrap_slurm(cmd, SLURM_PARAMETERS_FOR_BIGSTITCHER, slurm_log_dir,
                                after_slurm_jobs=[job_number] if job_number else None, username=username, log_suffix=f'queue_bigstitcher')

        print(f'Queued BigStitcher alignment process number: {job_number}')

    return job_number






def get_intermediate_file_type_for_bigstitcher_alignment(final_file_type: str):
    '''
    Normalize the output format. 'ims' uses tile OME-Zarr after registration;
    other formats use fused_file_type for BigStitcher fusion.
    '''

    if final_file_type.lower() in ('omezarr', 'ome.zarr', '.ome.zarr'):
        return 'omezarr', 'omezarr'
    elif final_file_type.lower() == 'hdf5':
        return 'hdf5', 'hdf5'
    elif final_file_type.lower() == 'ims':
        return 'omezarr', 'ims'
    elif final_file_type.lower() == 'tiff':
        return 'omezarr', 'tiff'

    raise ValueError(f'Unsupported final file type for BigStitcher alignment: {final_file_type}')



@app.command()
def big_stitcher_align(dir_loc: Path, fused_file_type: str='omezarr', final_file_type: str='omezarr', ims_resolution_level: int=0, supernice: bool=False, stages: str='align+fuse', interest_points: Annotated[bool, typer.Option(help="Run interest-point detection and ICP refinement after phase-correlation registration")]=True):

    if supernice:
        set_super_nice()

    print('Setting up script to run omezarr alignment')
    from constants import SLURM_PARAMETERS_FOR_BIGSTITCHER
    from constants import SLURM_PARAMETERS_FOR_DEPENDENCIES
    from string_templates import BIGSTITCHER_ALIGN_TEMPLATE

    print(f'Extracting metadata from {dir_loc}')
    metadata_by_channel = collect_all_metadata(dir_loc)
    first_metadata_entry = get_first_entry(metadata_by_channel)
    slurm_log_dir = get_slurm_log_location(dir_loc)

    username = first_metadata_entry.get('username', "")
    source_omezarr_xml = does_dir_contain_bigstitcher_metadata(dir_loc)
    source_omezarr_dir = get_ome_zarr_directory_from_xml(source_omezarr_xml) if source_omezarr_xml else None
    if final_file_type.lower() == 'ims' and fused_file_type.lower() != 'omezarr':
        raise ValueError('Direct IMS export requires OME-Zarr source tiles; use --fused-file-type omezarr')
    reference_tile_omezarr = None
    if fused_file_type.lower() == 'omezarr' and final_file_type.lower() in {'ims', 'tiff'} and source_omezarr_dir is None:
        raise FileNotFoundError(f'Could not locate source OME-Zarr directory from BigStitcher metadata in {dir_loc}')
    if source_omezarr_dir is not None:
        reference_tile_omezarr = get_reference_multiscale_tile_path(source_omezarr_dir)

    direct_ims = fused_file_type.lower() == 'omezarr' and final_file_type.lower() == 'ims'
    if direct_ims and stages not in ('align+fuse', 'align'):
        raise ValueError('Direct IMS export needs registration; use --stages align+fuse or align')
    if direct_ims:
        # A previous fused montage is not evidence that this IMS run has aligned.
        skip_bigstitcher, skip_reason = False, ''
    else:
        skip_bigstitcher, skip_reason = should_skip_bigstitcher_run(
            dir_loc, fused_file_type, final_file_type, slurm_log_dir, metadata_by_channel)

    fused_out_dir_or_file = get_bigstitcher_fused_output_path(dir_loc, format=fused_file_type)
    ims_out_file = None
    if direct_ims and stages != 'align':
        ims_out_file = fused_out_dir_or_file.parent / f'{fused_out_dir_or_file.name[:-9]}.ims'
        if ims_out_file.is_file() and ims_out_file.stat().st_size > 0:
            print(f'Skipping direct IMS export: output already exists at {ims_out_file}')
            return
        if ims_out_file.exists():
            raise FileExistsError(f'Incomplete IMS output must be removed before retrying: {ims_out_file}')
    tiff_series_out_dir = None
    if fused_file_type.lower() == 'omezarr' and final_file_type.lower() in {'ims', 'tiff'}:
        tiff_series_out_dir = get_bigstitcher_tiff_series_output_path(fused_out_dir_or_file)

    if skip_bigstitcher:
        print(f'Skipping BigStitcher rerun: {skip_reason}')
        job_number = None
    elif stages == 'align' or direct_ims:
        bigstitcher_dir, fused_out_dir_or_file, macro_file = make_bigstitcher_slurm_dir_and_macro(dir_loc, format=fused_file_type, stages='align', interest_points=interest_points)
        cmd = BIGSTITCHER_ALIGN_TEMPLATE.format(macro_file)
        if direct_ims:
            cmd += f' && [ "{source_omezarr_xml}" -nt "{macro_file}" ]'
        cmd += f' && printf "BIGSTITCHER_ALIGN_SUCCESS: {Path(macro_file).name}\\n"'
        job_number = wrap_slurm(cmd, SLURM_PARAMETERS_FOR_BIGSTITCHER, slurm_log_dir,
                                after_slurm_jobs=None, username=username, log_suffix=f'align_only_bigstitcher')
        print(f'BigStitcher align-only process number: {job_number}')
    elif stages == 'fuse':
        bigstitcher_dir, fused_out_dir_or_file, macro_file = make_bigstitcher_slurm_dir_and_macro(dir_loc, format=fused_file_type, stages=stages)
        cmd = BIGSTITCHER_ALIGN_TEMPLATE.format(macro_file)
        # -nt (not just -e): a stale container from a previous run must not
        # count as success when BigStitcher refuses to create it
        cmd += f' && [ "{fused_out_dir_or_file}" -nt "{macro_file}" ]'
        cmd += f' && printf "BIGSTITCHER_SUCCESS: {Path(fused_out_dir_or_file).name}\\n"'
        job_number = wrap_slurm(cmd, SLURM_PARAMETERS_FOR_BIGSTITCHER, slurm_log_dir,
                                after_slurm_jobs=None, username=username, log_suffix=f'fuse_only_bigstitcher')
        print(f'BigStitcher fuse-only process number: {job_number}')
    else:
        bigstitcher_dir, fused_out_dir_or_file, macro_file = make_bigstitcher_slurm_dir_and_macro(dir_loc, format=fused_file_type, interest_points=interest_points)
        cmd = BIGSTITCHER_ALIGN_TEMPLATE.format(macro_file)
        # -nt (not just -e): a stale container from a previous run must not
        # count as success when BigStitcher refuses to create it
        cmd += f' && [ "{fused_out_dir_or_file}" -nt "{macro_file}" ]'
        cmd += f' && printf "BIGSTITCHER_SUCCESS: {Path(fused_out_dir_or_file).name}\\n"'
        if BIGSTITCHER_CHROMATIC_CORRECTION and len(metadata_by_channel) > 1:
            log_suffix = 'align_fuse_bigstitcher_chromatic'
            print(f'BigStitcher align with native chromatic correction (compare channels, {len(metadata_by_channel)} channels) then fuse')
        else:
            log_suffix = 'align_fuse_bigstitcher'

        job_number = wrap_slurm(cmd, SLURM_PARAMETERS_FOR_BIGSTITCHER, slurm_log_dir,
                                after_slurm_jobs=None, username=username, log_suffix=log_suffix)
        print(f'BigStitcher process number: {job_number}')

    if stages == 'align':
        return

    if direct_ims:
        from constants import (SLURM_PARAMETERS_VIRTUAL_IMS, VIRTUAL_IMS_READER_THREADS,
                               VIRTUAL_IMS_WRITER_THREADS, VIRTUAL_IMS_PREFETCHED_BLOCKS,
                               VIRTUAL_IMS_SOURCE_CACHE_GIB)
        from metadata import find_metadata_dir

        dataset_root = find_metadata_dir(dir_loc)
        if dataset_root is None:
            raise FileNotFoundError(f'Cannot find dataset root for registered mosaic: {dir_loc}')
        manifest_path = dataset_root / 'mosaic.json'
        manifest_command = f'{mesospim_root_application}/registered_mosaic.py'
        manifest_command += f' {shell_double_quote(source_omezarr_xml)} {shell_double_quote(dataset_root)}'
        manifest_job = wrap_slurm(
            manifest_command, SLURM_PARAMETERS_FOR_DEPENDENCIES, slurm_log_dir,
            after_slurm_jobs=[job_number], username=username, log_suffix='register_virtual_mosaic')

        channel_names, channel_colors = get_ims_channel_names_and_colors(metadata_by_channel)
        converter_script = LOCATION_OF_MESOSPIM_UTILS_INSTALL / 'virtual_ims_to_ims.py'
        cmd = get_pyimariswriter_root_application(converter_script)
        cmd += f' {shell_double_quote(manifest_path)} {shell_double_quote(ims_out_file)}'
        cmd += f' --level {ims_resolution_level}'
        cmd += ' --channel-names ' + ' '.join(shell_double_quote(name) for name in channel_names)
        cmd += ' --channel-colors ' + ' '.join(
            shell_double_quote(f'{rgb[0]},{rgb[1]},{rgb[2]}') for rgb in channel_colors)
        cmd += f' --reader-threads {VIRTUAL_IMS_READER_THREADS}'
        cmd += f' --writer-threads {VIRTUAL_IMS_WRITER_THREADS}'
        cmd += f' --max-prefetched-blocks {VIRTUAL_IMS_PREFETCHED_BLOCKS}'
        cmd += f' --source-cache-gib {VIRTUAL_IMS_SOURCE_CACHE_GIB}'
        if source_omezarr_dir.name.endswith('_GCORR.ome.zarr'):
            cmd += ' --ignore-saved-gains'
        export_job = wrap_slurm(
            cmd, SLURM_PARAMETERS_VIRTUAL_IMS, slurm_log_dir,
            after_slurm_jobs=[manifest_job], username=username, log_suffix='virtual_tiles_to_ims')
        print(f'Registered virtual tiles to IMS: {export_job} (manifest {manifest_job}, alignment {job_number})')
        return

    if final_file_type.lower() == 'omezarr' and not final_file_type.lower() == 'ims':
        if skip_bigstitcher:
            return
        cmd = f'{mesospim_root_application}/bigstitcher.py adjust-scale-in-bigstitcher-produced-ome-zarr'
        cmd += f' "{dir_loc}" "{fused_out_dir_or_file}"'
        cmd += f' && {mesospim_root_application}/bigstitcher.py apply-self-calibration-guard-cli "{dir_loc}" "{fused_out_dir_or_file}"'
        job_number = wrap_slurm(cmd, SLURM_PARAMETERS_FOR_DEPENDENCIES, slurm_log_dir,
                                after_slurm_jobs=[job_number] if job_number else None, username=username, log_suffix=f'fix_bigstitcher_omezarr_metadata')
        print(f'BigStitcher Fix OME-Zarr Metadata Scale: {job_number}')

    elif fused_file_type.lower() == 'omezarr' and final_file_type.lower() == 'tiff':
        fused_out_dir_or_file = ensure_path(fused_out_dir_or_file)
        tiff_series_dir_name = str(fused_out_dir_or_file.name[:-9]) + '_tiffstack'
        tiff_series_out_dir = fused_out_dir_or_file.parent / tiff_series_dir_name
        missing_tiff_planes_by_channel = get_missing_tiff_planes_by_channel(
            slurm_log_dir,
            tiff_series_out_dir,
            reference_tile_omezarr,
            num_channels=len(metadata_by_channel),
            resolution_level=ims_resolution_level,
        )

        if not missing_tiff_planes_by_channel:
            extraction_job_numbers = []
            print(f'Skipping OME-Zarr to TIFF extraction: complete TIFF stack with per-plane success markers already exists at {tiff_series_out_dir}')
        else:
            extraction_job_numbers = queue_omezarr_tiff_extraction_arrays(
                fused_omezarr_directory=fused_out_dir_or_file,
                reference_tile_omezarr_directory=reference_tile_omezarr,
                num_channels=len(metadata_by_channel),
                output_directory=tiff_series_out_dir,
                resolution_level=ims_resolution_level,
                slurm_log_dir=slurm_log_dir,
                username=username,
                after_slurm_jobs=[job_number] if job_number else None,
                missing_z_by_channel=missing_tiff_planes_by_channel,
                prefix='composite',
            )
            if extraction_job_numbers:
                job_number = extraction_job_numbers[-1]
            total_missing_tiff_planes = sum(len(z_values) for z_values in missing_tiff_planes_by_channel.values())
            print(f'Convert OME-Zarr to Tiff Stack: {extraction_job_numbers} ({total_missing_tiff_planes} missing planes across {len(missing_tiff_planes_by_channel)} channels)')
        return


def queue_omezarr_tiff_extraction_arrays(
    fused_omezarr_directory: Path,
    reference_tile_omezarr_directory: Path,
    num_channels: int,
    output_directory: Path,
    resolution_level: int,
    slurm_log_dir: Path,
    username: str = '',
    after_slurm_jobs: list[int] = None,
    missing_z_by_channel: dict[int, list[int]] = None,
    prefix: str = 'composite',
    batch_size: int = 10,
):
    from constants import SLURM_PARAMETERS_IMARIS_CONVERTER

    fused_omezarr_directory = ensure_path(fused_omezarr_directory)
    reference_tile_omezarr_directory = ensure_path(reference_tile_omezarr_directory)
    output_directory = ensure_path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    ome_zarr = OmeZarrV2Multiscale(reference_tile_omezarr_directory)
    level_info = ome_zarr.get_level_zyx_info(resolution_level)
    z_layers = level_info['z_layers']
    job_numbers = []
    dependency_job_ids = after_slurm_jobs

    for channel in range(num_channels):
        commands = []
        z_values = missing_z_by_channel.get(channel, []) if missing_z_by_channel is not None else range(z_layers)
        batch_starts = sorted({(int(z) // batch_size) * batch_size for z in z_values})

        for start_z in batch_starts:
            cmd = f'{mesospim_root_application}/omezarr.py extract-tiff-plane-batch'
            cmd += f' "{fused_omezarr_directory}" "{output_directory}"'
            cmd += f' --resolution-level {resolution_level}'
            cmd += f' --channel {channel}'
            cmd += f' --start-z {start_z}'
            cmd += f' --batch-size {batch_size}'
            cmd += f' --prefix {prefix}'
            commands.append(cmd)

        if not commands:
            continue

        job_number = submit_array(
            commands,
            output_directory,
            SLURM_PARAMETERS_IMARIS_CONVERTER,
            slurm_log_dir,
            after_slurm_jobs=dependency_job_ids,
            username=username,
            log_suffix=f'omezarr_to_tiff_stack_c{channel:02d}',
        )
        job_numbers.append(job_number)

    return job_numbers



@app.command()
def ims_conv_then_align(dir_loc: Path, metadata_dir: Path, file_type: str='.tif', ims_convert: bool=True, supernice: bool=False):

    if supernice:
        set_super_nice()

    # Collect all metadata from MesoSPIM acquisition directory and save to mesospim_metadata.json in the ims file dir
    print(f'Extracting metadata from {metadata_dir}')
    metadata_by_channel = collect_all_metadata(metadata_dir)
    first_metadata_entry = get_first_entry(metadata_by_channel)
    slurm_log_dir = get_slurm_log_location(dir_loc)
    res = first_metadata_entry.get('resolution')
    print(f'Resolution of mesospim tiles: {res}')

    username = first_metadata_entry.get('username',"")

    job_number = None
    out_dir = dir_loc
    if ims_convert:
        # IMS Convert
        print('Setting queueing IMS conversions on SLURM')
        from slurm import convert_ims_dir_mesospim_tiles_slurm_array
        job_number, out_dir = convert_ims_dir_mesospim_tiles_slurm_array(dir_loc, file_type=file_type, res=(res.z,res.y,res.x))

    # Dependency process that kicks off alignment following IMS Convert
    print('Setting up script to manage alignment calculation after IMS conversion')
    from constants import SLURM_PARAMETERS_FOR_MESOSPIM_ALIGN
    cmd = ''
    cmd += f'{mesospim_root_application}/align_py.py'
    cmd += f' {metadata_dir} {out_dir}'
    if job_number:
        job_number = wrap_slurm(cmd, SLURM_PARAMETERS_FOR_MESOSPIM_ALIGN, slurm_log_dir,
                                after_slurm_jobs=[job_number], username=username)
        print(f'Dependency process number: {job_number}')
    else:
        job_number = wrap_slurm(cmd, SLURM_PARAMETERS_FOR_MESOSPIM_ALIGN, slurm_log_dir,
                                after_slurm_jobs=None, username=username)

    # Dependency process that kicks off windows resampling
    print('Setting up script to manage resampling after alignment')
    from constants import SLURM_PARAMETERS_FOR_DEPENDENCIES
    cmd = ''
    cmd += f'{mesospim_root_application}/resample_ims.py write-auto-resample-message'
    cmd += f' {metadata_dir} {out_dir} {job_number}'
    job_number = wrap_slurm(cmd, SLURM_PARAMETERS_FOR_DEPENDENCIES, slurm_log_dir, after_slurm_jobs=[job_number], username=username)
    print(f'Dependency process number: {job_number}')



@app.command()
def big_stitcher_search(
    dir_loc: Path,
    fused_file_type: str = typer.Option('omezarr', help='Fused output format'),
    link_relative: str = typer.Option(None, help='Comma list of STAGE 1 relative link thresholds to search (default: config value plus 5.0 and 7.0)'),
    link_absolute: str = typer.Option(None, help='Comma list of STAGE 1 absolute link thresholds to search (default: config value plus 5.0)'),
    fuse: bool = typer.Option(True, help='Submit one fuse-only run with the winner after scoring'),
    dry_run: bool = typer.Option(False, help='Print the candidate list and commands without submitting'),
):
    '''Phase 3 search driver: coarse grid of align-only SLURM runs, then one
    scoring step that picks the winner and fuses once.

    Candidates run as a SLURM dependency chain (each align-only run overwrites
    the stitched XML registrations, so parallel runs would clobber each
    other). Every candidate copies the stitched XML to a per-candidate
    snapshot right after its run, and the final scoring step grades all
    candidates with the Phase 1 scorer, restores the winner's snapshot, and
    optionally submits exactly one fuse-only run.
    '''
    dir_loc = ensure_path(dir_loc)
    from constants import SLURM_PARAMETERS_FOR_BIGSTITCHER, SLURM_PARAMETERS_FOR_DEPENDENCIES
    from string_templates import BIGSTITCHER_ALIGN_TEMPLATE
    import bigstitcher as bs

    slurm_log_dir = get_slurm_log_location(dir_loc)
    stitched_xml = does_dir_contain_bigstitcher_metadata(dir_loc)
    if stitched_xml is None:
        raise FileNotFoundError(f'no bigstitcher xml under {dir_loc}')
    stitched_xml = ensure_path(stitched_xml)

    # candidate grid: config baseline plus the relaxed presets from the
    # analysis doc, overridden by explicit comma lists
    def _csv(value, default):
        if value:
            return [float(x) for x in str(value).split(',')]
        return default

    rel_values = _csv(link_relative, [BIGSTITCHER_LINK_RELATIVE, 5.0, 7.0])
    abs_values = _csv(link_absolute, [BIGSTITCHER_LINK_ABSOLUTE, 5.0])
    candidates = [(rel, ab) for rel in rel_values for ab in abs_values]
    print(f'search candidates ({len(candidates)}): ' + ', '.join(f'(rel {r}, abs {a})' for r, a in candidates))
    search_dir = dir_loc / 'bigstitcher'
    search_dir.mkdir(parents=True, exist_ok=True)

    prev_job = None
    for i, (rel, ab) in enumerate(candidates):
        tag = f'lr{rel:g}_la{ab:g}'
        # patch the module-level constants so the generated macro carries the
        # candidate values (the getters read them at call time)
        bs.BIGSTITCHER_LINK_RELATIVE = rel
        bs.BIGSTITCHER_LINK_ABSOLUTE = ab
        bs.BIGSTITCHER_ICP_MAXIMUM_ERROR = BIGSTITCHER_ICP_MAXIMUM_ERROR
        bs.BIGSTITCHER_ICP_LAMBDA = BIGSTITCHER_ICP_LAMBDA
        bigstitcher_dir, _, base_macro = make_bigstitcher_slurm_dir_and_macro(dir_loc, format=fused_file_type, stages='align')
        macro_file = search_dir / f'macro_align_{tag}.ijm'
        shutil.copyfile(base_macro, macro_file)
        snapshot = search_dir / f'snapshot_{tag}.xml'

        cmd = BIGSTITCHER_ALIGN_TEMPLATE.format(macro_file)
        cmd += f' && printf "BIGSTITCHER_ALIGN_SUCCESS: {macro_file.name}\\n"'
        cmd += f' && cp "{stitched_xml}" "{snapshot}"'
        if dry_run:
            print(f'[{tag}] would submit: {cmd}')
            continue
        job = wrap_slurm(cmd, SLURM_PARAMETERS_FOR_BIGSTITCHER, slurm_log_dir, after_slurm_jobs=[prev_job] if prev_job else None,
                         username="", log_suffix=f'search_{tag}_align_only_bigstitcher')
        print(f'[{tag}] align-only job: {job}')
        prev_job = job

    if dry_run:
        print('dry run: nothing submitted')
        return

    # final chained step: score every candidate, restore the winner, fuse once
    cmd = f'{mesospim_root_application}/automated.py big-stitcher-search-score'
    cmd += f' "{dir_loc}"'
    if fuse:
        cmd += ' --fuse'
    score_job = wrap_slurm(cmd, SLURM_PARAMETERS_FOR_DEPENDENCIES, slurm_log_dir,
                           after_slurm_jobs=[prev_job] if prev_job else None, username="",
                           log_suffix='search_scoring')
    print(f'scoring step job: {score_job} (runs after the last candidate)')
    print(f'{len(candidates)} align-only runs + exactly one fusion queued')


@app.command()
def big_stitcher_search_score(
    dir_loc: Path,
    fuse: bool = typer.Option(True, help='Submit one fuse-only run with the winner after scoring'),
):
    '''Score the align-only search runs, restore the winner's registrations,
    and optionally submit one fuse-only run. Runs after the search chain.
    '''
    from bigstitcher_scoring import parse_align_log, score_from_xml, alignment_quality_score, recommend_params
    import bigstitcher as bs

    dir_loc = ensure_path(dir_loc)
    slurm_log_dir = get_slurm_log_location(dir_loc)
    stitched_xml = does_dir_contain_bigstitcher_metadata(dir_loc)
    if stitched_xml is None:
        raise FileNotFoundError(f'no bigstitcher xml under {dir_loc}')
    stitched_xml = ensure_path(stitched_xml)
    search_dir = dir_loc / 'bigstitcher'

    logs = sorted(slurm_log_dir.glob('*search_*_align_only_bigstitcher.log'), key=lambda p: p.stat().st_mtime)
    if not logs:
        raise FileNotFoundError(f'no search align-only logs under {slurm_log_dir}')

    results_by_tag = {}
    for log_path in logs:  # sorted by mtime: the latest log per tag wins
        metrics = parse_align_log(log_path)
        params = metrics.get('params') or {}
        if 'link_relative' not in params or 'link_absolute' not in params:
            print(f'skipping {log_path.name}: no BIGSTITCHER_PARAMS line')
            continue
        rel = float(params['link_relative'])
        ab = float(params['link_absolute'])
        tag = f'lr{rel:g}_la{ab:g}'
        snapshot = search_dir / f'snapshot_{tag}.xml'
        xml_metrics = None
        xml_error = None
        if snapshot.exists():
            try:
                xml_metrics = score_from_xml(snapshot)
            except (ValueError, ET.ParseError) as exc:
                xml_error = f'{type(exc).__name__}: {exc}'
        elif not snapshot.exists():
            xml_error = f'snapshot not found: {snapshot.name}'
        score, components = alignment_quality_score(metrics, xml_metrics)
        recs = recommend_params(metrics, xml_metrics)
        results_by_tag[tag] = {
            'tag': tag, 'rel': rel, 'abs': ab, 'log': log_path,
            'metrics': metrics, 'xml_metrics': xml_metrics, 'xml_error': xml_error,
            'score': score, 'components': components, 'recommendations': recs,
        }

    results = list(results_by_tag.values())
    if not results:
        raise RuntimeError('no scoreable search runs found')

    print(f'=== search results ({len(results)} candidates) ===')
    for r in sorted(results, key=lambda x: x['score'], reverse=True):
        m = r['metrics']
        xs = r['xml_metrics']
        err = lambda v: 'n/a' if v is None else f'{v:.2f}px'
        print(f"[{r['tag']}] SCORE {r['score']:.1f}/100  first-round {err(m['first_round_avg_error'])}  "
              f"final {err(m['final_avg_error'])}  dropped {m['dropped_links']}  added {m['added_strong_links']}")
        if xs is not None:
            from bigstitcher_scoring import dominant_scale_offset, dominant_residual_px
            s = dominant_scale_offset(xs)
            sc = dominant_residual_px(xs)
            print(f"    grid fit: scale offset {'n/a' if s is None else f'{s:+.2f}%'}  "
                  f"residual scatter {'n/a' if sc is None else f'{sc:.2f}px'}")
        elif r['xml_error']:
            print(f"    grid fit: unavailable ({r['xml_error']})")
        for rec in r['recommendations']:
            print(f"    -> {rec}")

    def _scoreable(r):
        m = r['metrics']
        return (m.get('first_round_avg_error') is not None or m.get('final_avg_error') is not None
                or bool(m.get('dropped_links')) or bool(m.get('added_strong_links')))
    # a candidate with no scoreable metrics (e.g. a single-tile dataset) would
    # win vacuously at the neutral score of 100 - prefer real measurements
    winner = max(results, key=lambda x: (_scoreable(x), x['score']))
    if not _scoreable(winner):
        print('WARNING: no candidate produced scoreable metrics (no error lines, no links) - '
              'the dataset may have too few tiles for a search')
    print(f"WINNER: [{winner['tag']}] score {winner['score']:.1f}/100")

    snapshot = search_dir / f"snapshot_{winner['tag']}.xml"
    if snapshot.exists():
        shutil.copyfile(snapshot, stitched_xml)
        print(f'restored winner registrations from {snapshot.name} into {stitched_xml.name}')
    else:
        print(f'WARNING: winner snapshot {snapshot.name} not found; the fused output would use the LAST candidate\'s registrations')
        if fuse:
            print('skipping fusion: restore the winner snapshot manually or re-run the winning candidate first')
            fuse = False

    if fuse:
        print('submitting one fuse-only run with the winner registrations')
        big_stitcher_align(dir_loc, fused_file_type='omezarr', final_file_type='omezarr', stages='fuse')


if __name__ == "__main__":
    app()
