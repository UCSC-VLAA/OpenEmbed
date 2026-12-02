"""WeMM-style Stage-1 training stack for Qwen3.5 embedding models.

Kept out of ``src/training/`` on purpose: ``training/__init__.py`` imports the
TensorFlow data pipeline, and the pure modules here (registry, schedule,
prompt_format, packer, losses) must import with only numpy/jax so they can be
unit-tested on CPU. Do not add imports to this file.
"""
