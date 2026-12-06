# `python` Directory

## Overview
Out-of-process worker scripts executed in external runtimes (headless Blender Python and the isolated Image-to-3D CUDA Python `.venv`) rather than the host `harness` virtual environment.

## Subdirectories & Boundaries
- [blender_bridge](./blender_bridge/README.md): Headless Blender JSON-RPC 2.0 TCP server, AST/runtime `exec_bpy` sandbox, Tier-1 mesh/bake/rig/render/export handlers, and deterministic geometric QA validator.
- [img23d_worker](./img23d_worker/README.md): One-shot Image-to-3D CLI worker running `TripoSR`, `Hunyuan3D-2mini`, and `Hunyuan3D-Paint` with `< 4.0 GiB` VRAM caps and `F:\` cache isolation.
