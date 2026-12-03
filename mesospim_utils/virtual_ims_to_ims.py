"""Export registered virtual tiles with the native ImarisWriter library.

Load its shared library before NumPy or Zarr, as the fused-Zarr converter does.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys


def main() -> None:
    if '-h' in sys.argv or '--help' in sys.argv:
        from virtual_ims.export_ims import main as export_main
        export_main()
        return
    site_packages = os.environ.get('MESOSPIM_PYIW_SITE_PACKAGES')
    if not site_packages:
        raise RuntimeError('MESOSPIM_PYIW_SITE_PACKAGES is required for virtual IMS export')
    library = Path(site_packages) / 'PyImarisWriter' / 'libbpImarisWriter96.so'
    if not library.is_file():
        raise FileNotFoundError(f'PyImarisWriter library not found: {library}')
    ctypes.CDLL(str(library))
    sys.path.append(site_packages)  # Keep this interpreter's Zarr 3, not PyIW's Zarr 2.

    from virtual_ims.export_ims import main as export_main

    export_main()


if __name__ == '__main__':
    main()
