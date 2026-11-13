"""End-to-end inference: long recording -> preprocessing -> detector -> classifier (for positive windows) -> timeline of results.

Loads the trained models from models/ and can be run directly:
    uv run python -m drone_detection.pipeline data/inference/<recording>.wav
"""
