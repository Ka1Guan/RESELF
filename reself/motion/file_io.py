"""Write generated motion data without exposing incomplete files to later runs."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def atomic_torch_save(payload, destination):
    destination = Path(destination)
    with NamedTemporaryFile(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp", delete=False
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        torch.save(payload, temporary_path)
        mode = destination.stat().st_mode & 0o777 if destination.exists() else 0o644
        temporary_path.chmod(mode)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)
