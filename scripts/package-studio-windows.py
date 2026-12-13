"""Package a Windows desktop build with just its runtime dependencies."""

import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED


def package(directory, extras):
    archive = directory / 'Allpaka-Studio-Windows-x64.zip'
    files = {'Allpaka Studio.exe': directory / 'allpaka-studio.exe',
             'allpaka.exe': directory / 'allpaka.exe'}
    files.update({name: directory / name for name in extras})
    sums = []
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=9) as zipfile:
        for name, source in files.items():
            data = source.read_bytes()
            if not data.startswith(b'MZ'):
                raise ValueError(f'Invalid Windows executable {name}')
            sums.append(f'{hashlib.sha256(data).hexdigest()}  {name}\n')
            zipfile.writestr(name, data)
        zipfile.writestr('SHA256SUMS', ''.join(sums))
    with ZipFile(archive) as zipfile:
        if zipfile.testzip() is not None:
            raise ValueError(f'Failed to verify {archive}')
    print(archive)


if __name__ == '__main__':
    package(Path(sys.argv[1]), sys.argv[2:])
