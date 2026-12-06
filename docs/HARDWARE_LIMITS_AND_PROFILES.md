# Hardware Limits and Model Profiles (RTX 4050 6 GB + `F:\` Isolation)

* **Author:** sharanya
* **Date:** 2026-12-06
* **Sources:** [harness.toml](../harness.toml), [LESSONS_LEARNED_6e5f1cf8.md](./LESSONS_LEARNED_6e5f1cf8.md), [bench_low_20261206_080345_355f28.json](../benchmarks/results/bench_low_20261206_080345_355f28.json), and production Img23D runs `20261206_082603_20421c` (`byte`), `20261206_102619_e0dd5c` (`dev_head`), and `20261206_103631_9d34a5` (`kurta_portrait`).

---

## 1. Hardware Envelope

| Resource | Specification / Measured Limit | Harness Enforcement |
| :--- | :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4050 Laptop (`6141 MiB` total VRAM via `nvidia-smi`; `4.8–5.3 GiB` usable on Windows 11 after WDDM desktop compositor allocation) | `vram_budget_mb = 5300` in `harness.toml`; single async `GpuLeaseManager` mutex (`src/harness/gpu_lease.py`) serializes all GPU consumers. |
| **Pre-Flight VRAM Gates** | Tier `low`: `>= 2800 MiB` free; Tier `high`: `>= 4400 MiB` free; Img23D / Cycles: `>= 4000 MiB` free (`4200 MiB` recommended in `6e5f1cf8`) | Checked via `nvidia-smi` inside `GpuLeaseManager.acquire()` before launching `llama-server.exe`, `img23d_worker`, or isolated Cycles `blender.exe`. |
| **System RAM** | `31.73 GB` physical RAM | Offloaded model shards (`mmgp profile=4`, `Qwen2.5-Coder-7B -ngl 26`) spill safely into host RAM without swapping to `C:\`. |
| **Storage (`C:\` vs `F:\`)** | `C:\` system drive constrained (`~17–21 GB` free in `6e5f1cf8`); `F:\` primary workspace (`~138+ GB` free) | `harness.toml` and subprocess env builders pin `.venv`, `llama-server.exe`, GGUF weights, `.blender_cfg`, `HF_HOME`, `HF_MODULES_CACHE`, `HY3DGEN_MODELS`, `TORCH_HOME`, `U2NET_HOME`, `PIP_CACHE_DIR`, `UV_CACHE_DIR`, `TMP`/`TEMP`, `conversations/`, `scratch/`, `benchmarks/`, and `artifacts/` to `F:\`. |
| **Thermal Ceiling & Hysteresis** | `82°C` upper ceiling; `68°C` cool-down resume target | `GpuLeaseManager.acquire(..., max_temp_c=82, cooldown_target_c=68)` blocks the next lease until GPU temp drops to `<= 68°C` whenever `> 82°C` is observed. |
| **Process & VRAM Teardown** | `0 MiB` retained CUDA context after stage exit (verified `0 MiB / 6141 MiB` used at `62°C` after Run 1 `20261206_102619_e0dd5c` and `63°C` after Run 2 `20261206_103631_9d34a5`) | `Win32JobObject` (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) binds `llama-server.exe`, `img23d_worker`, and Cycles child `blender.exe` processes; Ollama backends send `keep_alive: 0`; persistent Blender daemon sets `CUDA_VISIBLE_DEVICES=""` (`0 MiB` GPU). |

---

## 2. Measured Model Telemetry

All values below are measured on this RTX 4050 Laptop (6 GB VRAM) + Windows 11 host across `6e5f1cf8`, `bench_low_20261206_080345_355f28`, and Img23D runs `20261206_082603_20421c`, `20261206_102619_e0dd5c`, and `20261206_103631_9d34a5`.

| Component / Model | Tier / Config (`harness.toml`) | Measured Peak VRAM | Measured Temp | Observed Latency | Capabilities & Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`gemma-4-E2B-it-Q4_K_M.gguf`** (`+ mmproj-gemma-4-E2B-it-f16.gguf`) | `[models.low]`: `ctx_size=4096`, `ngl=99`, `min_free_vram_mb=2800`, `allow_exec_bpy=false`, `supports_vision=true` | `~2.96 GB` GGUF (`0 MB` delta logged in `bench_low` turns) | `62–64°C` (`bench_low` case peaks) | Plan `6.47–7.09s`; procedural turns `2.86–6.02s`; repair turns `7.25–9.53s` | Fast single-GGUF text + vision planning and Tier-1 JSON actions; scored `91.0/100` on `bench_01_procedural_crate` (`205.45s` total). |
| **`Qwen2.5-Coder-7B-Instruct-Q4_K_S.gguf`** | `[models.high]` coder: `ctx_size=8192`, `ngl=26`, `min_free_vram_mb=4400`, `allow_exec_bpy=true`, `-fa on -ctk q8_0 -ctv q8_0` | `~3.95 GB` active VRAM (`0–228 MB` delta logged over run turns) | Within `<= 82°C` lease (`62–63°C` post-run) | Plan `6.05–6.12s`; repair turns `1.86–3.44s` | Unlocks sandboxed `exec_bpy` (`allow_exec_bpy=true`) alongside Tier-1 ops with fast structured repair turns. |
| **`Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf`** (`+ mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf`) | `[models.high]` VLM: `ctx_size=8192`, `ngl=26`, `supports_vision=true` | `+164–228 MB` logged delta over baseline (`20261206_082603_20421c` `+169–171 MB`, `20261206_102619_e0dd5c` `+227–228 MB`, `20261206_103631_9d34a5` `+164 MB`) | Within `<= 82°C` lease (`62–63°C` post-run) | `5.66–14.81s` warm (`46.81s` cold first turn in `20261206_082603_20421c`) | Reviews `<= 1344x896` contact sheets (`FRONT`, `BACK`, `LEFT`, `RIGHT`, `TOP`, `HERO_3Q`, `WIREFRAME`, `MACRO_DETAIL`, `UV`); scored `79–81/100` across the 3 runs. |
| **`TripoSR`** | `fp16`, `mc_resolution=256`, `chunk=8192`, CPU `mcubes` shim | `1601 MiB` (`1601 MB` in `bench_02_img23d_bare_prop` & `6e5f1cf8`) | `64°C` (`bench_02` peak) | `2–3s` pure inference (`6e5f1cf8`); `14.00s` full worker stage (`bench_02`) | MIT draft reconstruction (`62,254` raw faces in `bench_02`); vertex color only (requires Blender UV + Cycles bake). |
| **`Hunyuan3D-2mini`** (`octree=256`) | `mmgp profile=4`, `budgets={"*": 2200}`, `fp16`, `steps=30`, `guidance_scale=5.5`, `max_faces=60000` | `2253.8 MiB` (`2254 MB` combined with Paint in Runs `20421c`, `e0dd5c`, `9d34a5`) | `<= 63°C` post-run (`58–63°C` window) | `152.33–155.87s` combined `hunyuan2mini_paint` (`162.05s` with delight) | Good silhouette & garment folds on stylized bodies; `256` leaves only `~65–75` voxels across faces on waist-up/wide inputs. |
| **`Hunyuan3D-2mini`** (`octree=384`) | `mmgp profile=4`, `budgets={"*": 2200}`, `fp16`, head-only `1024x1024` input on `#E5E7EB` | `~2,253.8 MiB` allocated (`2,358 MiB` reserved, `6e5f1cf8`) | `62–63°C` | `94–98s` per head (`6e5f1cf8`) | Higher voxel density (`860k–1.09M` raw -> `60,000` clean tris); prevents wavy cheek/jaw marching-cubes ripples on heads/busts. |
| **`Hunyuan3D-Paint`** | `1024x1024` `xatlas` UV albedo, precompiled `custom_rasterizer`, `vae.use_slicing=True`, `.safetensors`, `mmgp profile=4` | `~1,182.3 MiB` allocated (`2,084 MiB` reserved, `6e5f1cf8`) | `58–60°C` | `80–85s` per head standalone (`6e5f1cf8`) | High-detail multi-view projected albedo; falls back cleanly to `.safetensors` when `.bin` checkpoints are absent. |
| **`Hunyuan3D-Delight`** | `--delight` option in `hunyuan2mini_paint` | `<= 2253.8 MiB` peak (Run `20261206_103631_9d34a5`) | `63°C` post-run | `~9.7s` stage delta (`162.05s` vs `152.33s` in `e0dd5c`) | Suppresses harsh indoor/directional shadow bias (`albedo_delighted.png`, `1,204,751 bytes`); skip or passthrough on already flat soft-lit inputs. |
| **Blender 4.3.2 EEVEE Next** (Daemon) | `-b --factory-startup --disable-autoexec`, `CUDA_VISIBLE_DEVICES=""`, `AgX - Medium High Contrast`, `use_raytracing=False`, `ao.samples=6`, `taa_render_samples=24` | `0 MiB` CUDA VRAM (`CPU`/system OpenGL/Vulkan path) | N/A (`0 MiB` CUDA) | `0.522–0.596 s/frame` at `1080x1920` (`6e5f1cf8`, vs `4.35 s/frame` with raytracing on) | Runs mesh cleanup, retopo, UV packing, delighting, QA checks, multi-view contact sheets, and `.glb`/`.fbx`/`.usd` export. |
| **Blender 4.3.2 Isolated Cycles** (Bake) | Short-lived child via `run_isolated_cycles_op`, sequential `FLOAT32` passes (`Albedo`, `Normal`, `AO`, `Roughness`, `Metallic`, `ORM`), CPU fallback on OOM | Bounded `< 4.0 GiB` (requires `min_free_vram_mb=4000`) | Within `<= 82°C` lease | `~10–15s` full productionize + bake window in Runs `20421c`, `e0dd5c`, `9d34a5` | Killed via `Win32JobObject` immediately after writing PNG textures, freeing 100% of VRAM before VLM critique. |

### Observed End-to-End Run & Benchmark Baselines

* **`bench_low_20261206_080345_355f28`** (`low` tier, `--skip-vlm`, `308.83s` total active, `0.00s` cooldown):
  * `bench_01_procedural_crate`: `PASS`, `qa_score=91.0`, `205.45s`, `62°C`.
  * `bench_02_img23d_bare_prop` (`triposr`): `FAIL` (`qa_score=63.55 < 75.0`), `89.50s`, `1601 MB` peak VRAM, `64°C` (initial `cleanup_mesh` loops hit QuadriFlow/decimation limits before Fix 1.1).
  * `bench_03_qa_repair_loop`: `FAIL` (`qa_score=55.4 < 85.0`), `13.88s`, `64°C` (`low` tier chose `finish` early before Fix 1.5).
* **Run 1 (`20261206_082603_20421c` — `byte_ref.jpg` stylized female A-pose character)**: `high` tier, `hunyuan2mini_paint`, `bare_first=True`, `qa_score=80.28`, `vlm_score=80`, `2254 MB` peak Img23D VRAM (`155.87s` base gen), `female_character.glb` exported.
* **Run 2 (`20261206_102619_e0dd5c` — `dev_head_ref.jpg` stylized male head bust)**: `high` tier, `hunyuan2mini_paint`, `bare_first=True`, `543.1s` total (`152.33s` base gen, `2253.8 MiB` peak VRAM), `qa_score=81.78`, `vlm_score=81`, `male_head_bust.glb` (`18,720,172 bytes`), `0 MiB` VRAM at `62°C` post-run.
* **Run 3 (`20261206_103631_9d34a5` — `kurta_portrait_ref.jpg` indoor portrait)**: `high` tier, `hunyuan2mini_paint`, `delight=True`, `bare_first=True`, `293.4s` total (`162.05s` base gen, `2253.8 MiB` peak VRAM), `qa_score=79.72`, `vlm_score=79`, `young_indian_man.glb` (`7,836,300 bytes`), `0 MiB` VRAM at `63°C` post-run.
* **Run 4 (`20261206_110859_42f871` — `kurta_pixar_ref.jpg` Pixar A-pose A/B comparison)**: `high` tier, `hunyuan2mini_paint`, `octree=256`, `bare_first=True`, `339.8s` total (`184.01s` base gen, `2254 MB` peak VRAM), `qa_score=92.92` (`+13.20` over raw photo Run 3 `79.72`; exact `25,000` tris, `0` degenerate faces, `0` duplicate vertex clusters, `0` dimension violations), `vlm_score=92` (`+13` over Run 3 `79`), `young_indian_man.glb` (`9,967,076 bytes`), `0 MiB` VRAM at `64°C` post-run.

---

## 3. Hard Limits (What Breaks on 6 GB VRAM)

1. **Concurrent GPU stages**: Running an LLM (`2.96–3.95 GB`), VLM, Image-to-3D (`1.6–2.36 GB`), or Cycles simultaneously overflows `4.8–5.3 GiB` usable VRAM, causing CUDA OOM crashes or PCIe shared-memory spilling. Even a persistent FastAPI PyTorch sidecar retains `300–600 MiB` of cached CUDA allocations on Windows after `torch.cuda.empty_cache()`.
2. **Oversized VLM and 10–24 GB Image-to-3D checkpoints**:
   * `Llama 3.2 11B Vision` (`~6.85 GB` with `mmproj`) exceeds total physical VRAM (`6141 MiB`).
   * `TRELLIS.2` (`16–24 GB` VRAM) and `Hunyuan3D 2.1` (`10–24 GB` VRAM) cannot fit within the `5300 MiB` hardware budget.
3. **Simultaneous multi-buffer 4K Cycles bakes**: Baking multiple 4K `FLOAT32` PBR passes at once exhausts GPU memory; `ops_bake.py` restricts GPU Cycles to sequential single-map bakes inside a short-lived child process with CPU fallback.
4. **Wide or cluttered indoor photos at `octree=256`**: Waist-up and indoor scenes spend `~70%` of `256` marching-cubes voxels on torso/background volume (`~65–75` voxels on the face in `6e5f1cf8`), causing wavy cheek/jaw ripples, smudged facial details, and detached white cutout skirts (observed in Run `20261206_103631_9d34a5`). Isolate onto clean `#E5E7EB` or use tight `1024x1024` head crops at `--octree-res 384`.
5. **Writing caches or temporary files to `C:\`**: `C:\` has only `~17–21 GB` free. Unredirected Hugging Face weights, PyTorch caches, `uv`/pip wheels, MSVC build tools (`~8.5 GB`), Blender user configs, or large pagefiles cause disk exhaustion.
6. **EEVEE raytracing on batch renders**: Enabling `eevee.use_raytracing=True` raises `1080x1920` frame time from `~0.55 s/frame` to `4.35 s/frame` (`~8x` slower).

---

## 4. Golden Recipes (Best Results for This GPU + Models)

### Recipe 1 — Hard-Surface Procedural Prop
Use `[models.high]` (`allow_exec_bpy=true`) for multi-part mechanical props, or `[models.low]` when targeting Tier-1 primitives only (`bench_01_procedural_crate` scored `91.0/100`):

```powershell
& "F:\Ai model harness\.venv\Scripts\harness.exe" generate `
  "weathered wooden crate with iron corner brackets" `
  --model-tier high `
  --engine gltf_opengl `
  --poly-budget 4000 `
  --format glb
```

### Recipe 2 — Stylized Head / Bust (`--octree-res 384`)
Crop the reference image to `1024x1024` (`0°` front yaw, closed neutral lips, no glasses, `75–80%` fill) and force `--octree-res 384` (which `--octree-res auto` also selects when `head`, `bust`, `portrait`, or `face` appears in the prompt or filename):

```powershell
& "F:\Ai model harness\.venv\Scripts\harness.exe" img23d "F:\Ai model harness\inputs\dev_head_ref.jpg" `
  --prompt "Stylized 3D male head bust, front-facing, swept brown hair, light stubble beard, brown eyes, neutral studio lighting, clean production topology and matte skin/hair PBR" `
  --backend hunyuan2mini_paint `
  --bare-first `
  --octree-res 384 `
  --model-tier high `
  --poly-budget 25000
```

### Recipe 3 — Full-Body Stylized Character
For clean studio-lit character turnarounds (such as A-pose character sheets), run `hunyuan2mini_paint` with `--bare-first` (`--octree-res auto` -> `256` to preserve fast `< 160s` geometry + `1024` UV paint within `2254 MiB`). Append `--rig` only when an explicit 4-bone-limited humanoid armature is required:

```powershell
& "F:\Ai model harness\.venv\Scripts\harness.exe" img23d "F:\Ai model harness\inputs\byte_ref.jpg" `
  --prompt "Stylized 3D female character in A-pose with dark bob hair, warm tan skin, gold collar necklace, yellow v-neck top, and matte navy blazer and trousers, clean production topology and PBR textures" `
  --backend hunyuan2mini_paint `
  --bare-first `
  --model-tier high `
  --poly-budget 25000
```

### Recipe 4 — Cluttered Real-World Photo (`--stylize-input pixar` or `clean_studio --delight`)
For real-world indoor photos with directional shadows or background clutter, use `--stylize-input pixar` with a configured `[stylizer]` backend in `harness.toml` (`external_cmd` or `local_model_dir` for `local_diffusers`), matching the verified A-pose studio turnaround input that lifted `kurta_portrait` from GeoQA `79.72` / VLM `79` (`20261206_103631_9d34a5`) to GeoQA `92.92` / VLM `92` (`20261206_110859_42f871`). When `[stylizer]` is unconfigured and `fallback_to_clean_studio = true` (default), `--stylize-input pixar` automatically falls back to CPU `clean_studio`:

```powershell
# With [stylizer].external_cmd or [stylizer].local_model_dir configured in harness.toml:
& "F:\Ai model harness\.venv\Scripts\harness.exe" img23d "F:\Ai model harness\inputs\kurta_portrait_ref.jpg" `
  --prompt "3D character of a young Indian man in a cream and gold patterned kurta with curly dark hair and light beard" `
  --backend hunyuan2mini_paint `
  --stylize-input pixar `
  --bare-first `
  --model-tier high `
  --poly-budget 25000

# Zero-VRAM CPU studio cleanup + delighting directly:
& "F:\Ai model harness\.venv\Scripts\harness.exe" img23d "F:\Ai model harness\inputs\kurta_portrait_ref.jpg" `
  --prompt "3D character of a young Indian man seated in a cream and gold patterned kurta with curly dark hair, light beard, and wristwatch, clean production topology and matte fabric/skin PBR" `
  --backend hunyuan2mini_paint `
  --stylize-input clean_studio `
  --delight `
  --bare-first `
  --model-tier high `
  --poly-budget 25000
```

### Recipe 5 — Fast MIT Draft (`--backend triposr`)
When quick shape exploration (`~1601 MiB` peak VRAM, `~2–3s` model pass / `~14s` worker stage) matters more than multi-view painted albedo, run `triposr` with `--model-tier low`:

```powershell
& "F:\Ai model harness\.venv\Scripts\harness.exe" img23d "F:\byte-dev-img2-3d\inputs\byte_rembg.png" `
  --prompt "bare stylized prop draft with clean normalized pivot and baked PBR maps" `
  --backend triposr `
  --bare-first `
  --model-tier low `
  --poly-budget 15000
```
