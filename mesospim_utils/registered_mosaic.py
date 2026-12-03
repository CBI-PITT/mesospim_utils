"""Turn BigStitcher view registrations into integer virtual-IMS tile positions.

The virtual compositor deliberately implements translations, not affine
resampling. The discarded subpixel and rotation components are reported.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import tempfile
from xml.etree import ElementTree as ET

import numpy as np


def _round(value: float) -> int:
    return int(math.copysign(math.floor(abs(value) + 0.5), value))


def _affine(view_transform: ET.Element) -> np.ndarray:
    text = view_transform.findtext('affine')
    values = [float(v) for v in (text or '').split()]
    if len(values) != 12 or not all(math.isfinite(v) for v in values):
        raise ValueError('BigStitcher ViewTransform must contain 12 finite affine values')
    matrix = np.eye(4)
    matrix[:3, :] = np.asarray(values).reshape((3, 4))
    return matrix


def _registered_views(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    zarr_element = root.find('./SequenceDescription/ImageLoader/zarr')
    if zarr_element is None or not zarr_element.text:
        raise ValueError(f'{xml_path}: missing ImageLoader/zarr path')
    if zarr_element.get('type') not in ('relative', 'absolute'):
        raise ValueError(f'{xml_path}: unsupported Zarr path type')
    collection = Path(zarr_element.text)
    if not collection.is_absolute():
        collection = xml_path.parent / collection
    collection = collection.resolve()
    zgroups = {int(entry.get('setup')): entry.get('path') for entry in
               root.findall('./SequenceDescription/ImageLoader/zgroups/zgroup')}
    if len(zgroups) != len(root.findall('./SequenceDescription/ImageLoader/zgroups/zgroup')):
        raise ValueError(f'{xml_path}: duplicate Zarr view setup')
    setups = {}
    for element in root.findall('./SequenceDescription/ViewSetups/ViewSetup'):
        setup_id = int(element.findtext('id'))
        voxel = [float(v) for v in (element.findtext('voxelSize/size') or '').split()]
        if (len(voxel) != 3 or any(not math.isfinite(v) or v <= 0 for v in voxel)
                or setup_id in setups):
            raise ValueError(f'{xml_path}: invalid ViewSetup voxel size or duplicate setup {setup_id}')
        setups[setup_id] = (int(element.findtext('attributes/channel')),
                            int(element.findtext('attributes/tile')), voxel,
                            [int(v) for v in (element.findtext('size') or '').split()])
    views = {}
    for element in root.findall('./ViewRegistrations/ViewRegistration'):
        setup_id = int(element.get('setup'))
        if element.get('timepoint') != '0' or setup_id not in setups or setup_id not in zgroups:
            raise ValueError(f'{xml_path}: unexpected registration setup/timepoint {setup_id}')
        if setup_id in views:
            raise ValueError(f'{xml_path}: duplicate registration for setup {setup_id}')
        channel, tile, voxel, size = setups[setup_id]
        if len(size) != 3 or any(v <= 0 for v in size):
            raise ValueError(f'{xml_path}: invalid tile size for setup {setup_id}')
        matrix = np.eye(4)
        stitched = False
        stage_position = None
        transforms = element.findall('ViewTransform')
        for index, transform in enumerate(transforms):
            affine = _affine(transform)
            name = transform.findtext('Name') or transform.findtext('name')
            if name == 'Stitching Transform':
                stitched = True
            if (name == 'Translation to Regular Grid' or
                    (name is None and index == len(transforms) - 2 and
                     np.allclose(affine[:3, :3], np.eye(3), atol=1e-8))):
                stage_position = (float(affine[1, 3]), float(affine[0, 3]))
            matrix = matrix @ affine  # BigStitcher applies transforms in XML order.
        if not stitched:
            raise ValueError(f'{xml_path}: setup {setup_id} has no Stitching Transform; alignment is incomplete')
        tile_path = (collection / zgroups[setup_id]).resolve()
        if not tile_path.is_dir() or not ((tile_path / '.zgroup').is_file() or
                                          (tile_path / 'zarr.json').is_file()):
            raise FileNotFoundError(f'OME-Zarr tile in registered XML not found: {tile_path}')
        ratio = voxel[2] / voxel[0]
        origin = np.array([matrix[2, 3] / ratio, matrix[1, 3], matrix[0, 3]])
        # Quantify the affine component that integer placement cannot reproduce.
        intended = np.diag([1., 1., ratio])
        corners = np.array([[x, y, z] for x in (0, size[0]) for y in (0, size[1])
                            for z in (0, size[2])], dtype=float)
        error = (matrix[:3, :3] - intended) @ corners.T
        error[2] /= ratio
        distortion = float(np.max(np.linalg.norm(error, axis=0)))
        views[(channel, tile)] = (tile_path, origin, stage_position, distortion, voxel)
    if not views or len(views) != len(zgroups) or len(views) != len(setups):
        raise ValueError(f'{xml_path}: incomplete registered view set')
    return views


def _channel_name(tile_path: Path) -> str:
    match = re.search(r'(?:^|_)Ch([A-Za-z0-9]+)(?:_|\.)', tile_path.name)
    if not match:
        raise ValueError(f'Cannot determine channel from tile name: {tile_path.name}')
    return f'Ch{match.group(1)}'


def _grid_from_stage(views: dict, first_channel: int) -> tuple[int, int]:
    stage = [item[2] for (channel, _), item in views.items() if channel == first_channel]
    if not stage or any(value is None for value in stage):
        raise ValueError('No mosaic.json and no regular-grid stage transforms in BigStitcher XML')
    rows = len({_round(y) for y, _ in stage})
    cols = len({_round(x) for _, x in stage})
    if rows * cols != len(stage):
        raise ValueError('Cannot infer a rectangular tile grid from BigStitcher stage transforms')
    return rows, cols


def build_registered_manifest(xml_path: Path, dataset_root: Path, original: dict | None) -> dict:
    xml_path, dataset_root = Path(xml_path), Path(dataset_root).resolve()
    views = _registered_views(xml_path)
    channels = sorted({key[0] for key in views})
    first_channel = channels[0]
    reference_voxel = views[(first_channel, 0)][4]
    if any(not np.allclose(item[4], reference_voxel, rtol=1e-7, atol=1e-9)
           for item in views.values()):
        raise ValueError(f'{xml_path}: incompatible voxel sizes between registered views')
    tile_count = sum(ch == first_channel for ch, _ in views)
    rows, cols = ((original['rows'], original['cols']) if original else
                  _grid_from_stage(views, first_channel))
    if rows * cols != tile_count:
        raise ValueError(f'Mosaic grid {rows}x{cols} does not match {tile_count} registered tiles')
    for channel in channels:
        if {tile for ch, tile in views if ch == channel} != set(range(tile_count)):
            raise ValueError(f'Channel {channel} has missing or duplicate tile numbers')
    reference = views[(first_channel, 0)][1]
    positions = {channel: [[_round(float(v)) for v in (views[(channel, tile)][1] - reference)]
                           for tile in range(tile_count)] for channel in channels}
    raw_channels = (original.get('channels') if original else None)
    if raw_channels is None and original and 'tiles' in original:
        raw_channels = [{'name': _channel_name(views[(first_channel, 0)][0]),
                         'tiles': original['tiles']}]
    by_name = {}
    for entry in raw_channels or []:
        names = tuple(Path(tile).name for tile in entry['tiles'])
        if names in by_name:
            raise ValueError('Duplicate channel tile lists in original mosaic manifest')
        by_name[names] = entry
    entries = []
    for channel in channels:
        paths = [views[(channel, tile)][0] for tile in range(tile_count)]
        names = tuple(path.name for path in paths)
        raw_entry = by_name.get(names)
        if original is not None and raw_entry is None:
            raise ValueError(f'XML tiles do not match original mosaic.json channel {channel}: {names[0]}')
        entry = dict(raw_entry) if raw_entry else {'name': _channel_name(paths[0])}
        entry['tiles'] = [os.path.relpath(path, dataset_root) for path in paths]
        if channel != first_channel:
            entry['positions_zyx'] = positions[channel]
        else:
            entry.pop('positions_zyx', None)
        entries.append(entry)
    result = dict(original) if original else {
        'rows': rows, 'cols': cols, 'overlap_yx': [0.1, 0.1],
        'chunk_shape_zyx': [32, 256, 256], 'blend': 'feather',
        'gzip_level': 0, 'cache_chunks': 8, 'max_concurrent_chunks': 4,
        'name': xml_path.stem, 'mount_path': 'stitched.ome.zarr',
    }
    if len(channels) == 1 and (original is None or 'channels' not in original):
        result.pop('channels', None)
        result['tiles'] = entries[0]['tiles']
    else:
        result.pop('tiles', None)
        result['channels'] = entries
    result['positions_zyx'] = positions[first_channel]
    result['rows'], result['cols'] = rows, cols
    max_distortion = max(item[3] for item in views.values())
    max_rounding = max(float(np.max(np.abs(views[(ch, tile)][1] - reference - positions[ch][tile])))
                       for ch, tile in views)
    print(f'Registered {len(views)} views; max ignored affine displacement: '
          f'{max_distortion:.3f} voxels; max subpixel rounding: {max_rounding:.3f} voxels', flush=True)
    if result.get('flip_x') or result.get('flip_y'):
        print('Preserving mosaic tile flips; BigStitcher registrations use the source pixel orientation. '
              'Check overlap seams when flips are enabled.', flush=True)
    return result


def publish_registered_manifest(xml_path: Path, dataset_root: Path) -> Path:
    dataset_root = Path(dataset_root).resolve()
    manifest = dataset_root / 'mosaic.json'
    backup = dataset_root / 'mosaic.json.raw'
    original_path = backup if backup.is_file() else manifest
    original = json.loads(original_path.read_text()) if original_path.is_file() else None
    registered = build_registered_manifest(xml_path, dataset_root, original)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', prefix='.mosaic-registered-',
                                         suffix='.json', dir=dataset_root, delete=False) as output:
            temp_path = Path(output.name)
            json.dump(registered, output, indent=2, allow_nan=False)
            output.write('\n')
        if manifest.is_file() and not backup.exists():
            os.replace(manifest, backup)
            print(f'Preserved original mosaic at {backup}', flush=True)
        os.replace(temp_path, manifest)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    print(f'Published registered mosaic at {manifest}', flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description='Prepare virtual IMS mosaic from registered BigStitcher XML')
    parser.add_argument('xml_path', type=Path)
    parser.add_argument('dataset_root', type=Path)
    args = parser.parse_args()
    publish_registered_manifest(args.xml_path, args.dataset_root)


if __name__ == '__main__':
    main()
