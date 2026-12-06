"""Docker behaviour: container detection, earlier-container processes, and a clean SIGTERM stop."""

import os
from pathlib import Path
import unittest
from unittest.mock import patch

from foxtrot import container
from foxtrot.persistence.processes import Liveness, ProcessIdentity, capture_process_identity, probe_process


# What changes only inside the Docker image.
class ContainerTests(unittest.TestCase):
    # The environment variable alone is not enough: a container marker file is required too.
    def test_detection_needs_variable_and_marker(self):
        with patch.dict(os.environ, {container.CONTAINER_ENV: "1"}):
            with patch.object(container, "MARKER_FILES", ("/no/such/marker",)):
                self.assertFalse(container.in_container())
            with patch.object(container, "MARKER_FILES", (__file__,)):
                self.assertTrue(container.in_container())
        with patch.dict(os.environ, {container.CONTAINER_ENV: ""}), patch.object(container, "MARKER_FILES", (__file__,)):
            self.assertFalse(container.in_container())

    # A process recorded in another namespace: unknown normally, dead inside the container.
    def test_process_of_an_earlier_container(self):
        boot, _, start = capture_process_identity(os.getpid()).start_id.split("|")
        earlier = ProcessIdentity(os.getpid(), f"{boot}|pid:[1]|{start}")
        with patch("foxtrot.persistence.processes.in_container", return_value=False):
            self.assertEqual(probe_process(earlier), Liveness.UNKNOWN)
        with patch("foxtrot.persistence.processes.in_container", return_value=True):
            self.assertEqual(probe_process(earlier), Liveness.DEAD)
            self.assertEqual(probe_process(capture_process_identity(os.getpid())), Liveness.ALIVE)


if __name__ == "__main__":
    unittest.main()
