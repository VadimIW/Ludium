"""CPU-only process targets for the geometry worker supervisor tests."""

import time


def successful_worker(image, destination, seed, settings, report):
    report.put(("timing", "torch_import", 17))
    report.put(("progress", 0.6, "direct3d"))
    destination.write_bytes(b"glTF-supervised-result")
    report.put(("done", 12))
    time.sleep(0.75)


def slow_worker(image, destination, seed, settings, report):
    report.put(("progress", 0.2, "vecshape"))
    time.sleep(30)
