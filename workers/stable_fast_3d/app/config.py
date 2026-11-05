import os

class Config:
    MODEL_CACHE_DIR = os.environ.get("MODEL_CACHE_DIR", "/models")
    OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/outputs")
    MAX_CONCURRENT_JOBS = int(os.environ.get("MAX_CONCURRENT_JOBS", 1))
    MODEL_NAME = os.environ.get("MODEL_NAME", "stabilityai/stable-fast-3d")

config = Config()
