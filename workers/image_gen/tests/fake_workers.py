"""Stand-ins for `_isolated_generate_worker` that run in a real spawned process without a GPU."""
import os
import time


def ok_worker(model_dir, params, output_paths, result_queue):
    assert os.path.isdir(model_dir)
    result_queue.put({"type": "timing", "phase": "fake_worker_phase", "duration_ms": 1})
    result_queue.put({
        "type": "timing",
        "phase": "first_png",
        "duration_ms": round((time.perf_counter() - params["_process_started_at"]) * 1000),
    })
    for i, path in enumerate(output_paths):
        result_queue.put({"type": "progress", "value": (i + 1) / len(output_paths), "stage": f"image_{i + 1}"})
        # Not a real PNG: the content proves which seed produced which file
        with open(path, "wb") as f:
            f.write(b"\x89PNG" + str(params["seeds"][i]).encode())
    result_queue.put({"type": "result", "success": True, "output_paths": output_paths})


def fail_worker(model_dir, params, output_paths, result_queue):
    # A partial result must not be served after a failure
    with open(output_paths[0], "wb") as f:
        f.write(b"\x89PNG partial")
    result_queue.put({"type": "result", "success": False, "error": "CUDA_OOM: out of memory"})


def crash_worker(model_dir, params, output_paths, result_queue):
    os._exit(3)


def slow_worker(model_dir, params, output_paths, result_queue):
    time.sleep(60)


def slow_partial_worker(model_dir, params, output_paths, result_queue):
    with open(output_paths[0], "wb") as image:
        image.write(b"partial result")
    time.sleep(60)
