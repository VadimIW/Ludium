"""Stand-ins for `_isolated_generate_worker` that run in a real spawned process without a GPU."""
import os
import time


def ok_worker(image_paths, model_dir, params, output_path, result_queue):
    assert all(os.path.isfile(p) for p in image_paths)
    result_queue.put({"type": "progress", "value": 0.5, "stage": "sampling"})
    with open(output_path, "wb") as f:
        f.write(b"glTF" + str(params["seed"]).encode())
    result_queue.put({"type": "result", "success": True, "output_path": output_path})


def fail_worker(image_paths, model_dir, params, output_path, result_queue):
    result_queue.put({"type": "result", "success": False, "error": "CUDA_OOM: out of memory"})


def crash_worker(image_paths, model_dir, params, output_path, result_queue):
    os._exit(3)


def slow_worker(image_paths, model_dir, params, output_path, result_queue):
    time.sleep(60)
