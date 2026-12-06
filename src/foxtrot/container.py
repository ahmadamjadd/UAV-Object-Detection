"""Is Foxtrot running inside its Docker container?

Two things differ there: the website must listen on the container's own network
(Docker publishes it to this computer only), and a stopped container's processes
are all gone. Both the image's environment variable and the container runtime's
marker file are required, so an ordinary installation can never switch by accident.
"""

import os
from pathlib import Path

CONTAINER_ENV = "FOXTROT_IN_CONTAINER"  # set to "1" by the Dockerfile
MARKER_FILES = ("/.dockerenv", "/run/.containerenv")  # created by Docker / Podman


# True only in a container started from Foxtrot's image.
def in_container() -> bool:
    return os.environ.get(CONTAINER_ENV) == "1" and any(Path(marker).exists() for marker in MARKER_FILES)
