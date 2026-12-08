# `src` Directory

## Overview
Python host-side source root for the 3D asset production harness. Contains the installable `harness` package responsible for configuration, schemas, GPU lease serialization, artifact/checkpoint/`conversations/`/`scratch/` persistence, the 6-stage `ProductionPipeline` FSM, the sequential `BenchmarkRunner`, Typer CLI commands, and subprocess supervision of Blender, `llama-server`, and the Image-to-3D worker (plus optional Ollama HTTP inference).

## Subdirectories & Boundaries
- [harness](./harness/README.md): Core `ProductionPipeline` orchestrator, `studio.py` turnkey Colab/Jupyter facade, `BenchmarkRunner` (`benchmark.py`), `GpuLeaseManager` / `Win32JobObject`, `RunStore` checkpoints (geo + visual), `HarnessConfig` / `ModelProfile`, Pydantic/GBNF `schemas`, Typer `cli`, plus child adapters for `llm` (`llama_server`, `ollama`, `d1-omni` Jev review, `pixel_audit`, `ref_faithfulness`), `blender`, and `img23d` (isolated 2-step paint + stylizer).
