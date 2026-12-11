"""Reduce duplicate SDXL feature storage in the pinned, inference-only Docker copy."""
from pathlib import Path


def optimize(root):
    pipeline = root / "pipelines/pipeline_mvadapter_i2mv_sdxl.py"
    attention = root / "models/attention_processor.py"
    # The denoising UNet only reads this dictionary; the original dictionary
    # is also retained for the whole call, making the clone redundant.
    code = pipeline.read_text()
    before = '"ref_hidden_states": {k: v.clone() for k, v in ref_hidden_states.items()},'
    if code.count(before) != 1:
        raise ValueError("Check the installed MV-Adapter pipeline revision")
    pipeline.write_text(code.replace(before, '"ref_hidden_states": ref_hidden_states,  # Ludium: share read-only features'))
    # SDXL's cross-attention processors have use_ref=False and never look up
    # their own keys. Only the self-attention processors consume cached tensors.
    code = attention.read_text()
    before = "if cache_hidden_states is not None:"
    if code.count(before) != 2 or code.index(before) > code.index("reference_hidden_states = ref_hidden_states[self.name]"):
        raise ValueError("Check the installed MV-Adapter attention revision")
    attention.write_text(code.replace(before, "if cache_hidden_states is not None and self.use_ref:  # Ludium: cache consumers only", 1))


if __name__ == "__main__":
    optimize(Path("mvadapter"))
