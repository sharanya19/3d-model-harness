# Lessons Learned from Conversation `6e5f1cf8` (Image-to-3D & Blender Production)

Source analyzed: `C:\Users\sharanya\.gemini\antigravity\brain\6e5f1cf8-fec2-4fb7-82e1-432a77bbe558\.system_generated\logs\transcript.jsonl` (focusing on lines `1034–1233`, plus referenced worklogs/scripts in `F:\byte-dev-img2-3d\`).

This reference captures the concrete failures, verified fixes, and mandatory harness guardrails from building, grafting, rigging, and rendering stylized 3D broadcast characters (`Byte` & `Dev`) on this exact Windows 11 + **RTX 4050 Laptop (6 GB VRAM)** machine.

---

## 1. Failure Modes & Root Causes

| Category | What Failed | Root Cause | Impact |
| :--- | :--- | :--- | :--- |
| **Image-to-3D Framing & Voxels** | Wavy cheek/jaw marching-cubes ripples; missing nostril/philtrum depth (`r5`–`r6` plateaued at `83–87%`) | Waist-up `15°` 3/4 inputs at `octree_resolution=256` spent ~70% of voxels on clothing, leaving only ~65–75 voxels across the face and introducing L/R asymmetry. | Flat, lumpy faces that smoothing modifiers could soften (`Face_Smooth`) but never sharpen. |
| **Fused Accessories** | Z-fighting/speckle around Dev's glasses & eyes (`byte_base`/`dev_base`) | Running `Hunyuan3D-2mini` on `dev_input_1024.png` *with* glasses fused the bridge/frames into eye-socket geometry. | Overlapping meshes collided with swapped-in eyelids and eyeballs. |
| **Texture Baking & Compiler Blockers** | Front-orthographic projection baking (`bake_uv_textures.py`) caused sawtooth pixelation & smeared hoodie drawstring halos | Host lacked `MSVC` (`cl.exe`) and `nvcc` to compile `Hunyuan3D-2GP`'s `custom_rasterizer`, blocking native `Hunyuan3D-Paint` initially. | Pixelated hairline/lapel borders and torn chest texture artifacts on close-ups. |
| **UV & Material Bleed** | Bright white blink flashes & sclera crescents (`p7_blink_closeup.png`); flesh-colored bob hair tips & pale right-sideburn blotch | Eyelids used a paler shader or UVs near white texture borders + insufficient blink angles (`-41°/+15°`). `Hunyuan3D-Paint` 6-view projection bled skin onto hair tips/sideburns and exposed an inner-bob grey polygon. | Distracting white flashes during blinks and obvious blotches on 3/4 turns. |
| **Eye / Cornea / Specular Bleed** | Milky grey pupils, "startled" wide eyes, washed-out eyelids/blazers | Diffuse wash/shadow casting on `Cornea Shell`; high `UpperLid` angle (`35°` or `10°` drowsy); unlinked `Eye_Specular_Key` light hitting eyelids and lapels. | Lifeless eyes and grey specular streaks across matte navy fabric. |
| **Head/Body Grafting & Scale** | "Bobblehead" proportion (~12–14% oversized); exposed mid-throat shading ring; sawtooth skin/collar spikes; neckless Dev | Raw heads scaled too large; neck seam left exposed mid-throat without normal transfer; decimated neck triangles overlapped lapels/`Dev_CrewTee`; Dev head placed too low in hood. | Visible horizontal seam on `±15°` head turns and jagged triangle poke-through. |
| **2D Mouth Decals & 3D Viseme Bugs** | Sticker-like 2D `Mouth_Plane` with `<1 mm` jaw drop (`-0.00066 m`); later, 3D `Tongue` poked over lower lip & `vis_3_ah` over-puckered into an "O" | 2D decal lacked 3D parallax; after carving 3D cavity/teeth/tongue, `Tongue` sat too far forward (`-Y`) and teeth shaded dim grey instead of `#F3EFE8`. | Unnatural speech in `9:16` close-ups and two-shots. |
| **Rigging & Decimation** | Rigify (`116` bones) broke existing `33`-bone animation scripts; global decimation (`40k -> 10k`) crushed facial detail | Auto-rigging replaced the studio bone contract (`EDITORIAL_BONE_DIFF != []`), and unmasked `DECIMATE` simplified eyelids/lips equally with the torso. | Broken viseme/camera automation and faceted faces. |
| **Plastic CG Shading & Glare** | Waxy mannequin skin, shiny blazer/hoodie streaks, blown monitor corner glare blobs | Uniform `Principled BSDF` roughness (`~0.4–0.5`) without micro-noise/AO; default `Specular IOR Level=0.5`; uncalibrated rim lights & monitor glass roughness. | Harsh white specular bands on hair/clothes/background monitors. |
| **EEVEE Render Speed** | `1080×1920` rendered at `4.35 s/frame` (~64 min projected for 900 frames) | `eevee.use_raytracing=True`, heavy shader AO sampling, high TAA samples, and PNG compression overhead. | Severe iteration slowdown during 30s short rendering. |
| **VRAM, Disk & Windows Pitfalls** | `C:\` disk pressure (~17–21 GB free); HF `WinError 10054` IPv6 resets; missing `.bin` weights; concurrent `image-generator` HTTP `503`; `gdrive` `403` rate limits; stale `blender.exe` PIDs | Default caches wrote to `C:\`; Windows IPv6 reset HF connections; `Hunyuan3D-Paint` looked for `.bin` unless `.safetensors` fallback was patched; parallel `generate_image` hit capacity limits; `gdrive` uploads spaced `<3s` triggered `403`. | Crashes, stuck processes holding VRAM, and failed uploads/generations. |

---

## 2. What Worked & Verified Recipes

### A. 6 GB VRAM Local Image-to-3D (`RTX 4050`, `< 4.0 GB` Cap)
Verified in `F:\byte-dev-img2-3d\scripts\run_img2_3d.py` & `VERSION_3_HEAD_REGEN_WORKLOG.md`:
- **Environment & Memory Isolation:**
  - Pin `HF_HOME`, `HF_MODULES_CACHE`, `HY3DGEN_MODELS`, `TORCH_HOME`, `U2NET_HOME`, `PIP_CACHE_DIR`, `UV_CACHE_DIR`, `TMP`, `TEMP` to `F:\...` (never `C:\`).
  - Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
  - Enforce `torch.cuda.set_per_process_memory_fraction(frac, device=0)` (`reserve_vram=2.0 GB`, `hard_cap=4.0 GB`).
  - Pre-flight GPU guard via `nvidia-smi`: require `vram_free_mib >= 4200` and cool-down `gpu_temp_c <= 68.0°C` between sequential runs.
  - Windows HF network fix: `urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET`.
- **`Hunyuan3D-2mini` via `Hunyuan3D-2GP` (`mmgp` `profile=4`):**
  - `offload.profile(pipe, profile_no=4, budgets={"*": 2200}, pinnedMemory="i23d_worker/model")` in `torch.float16`.
  - Head-only portrait inputs (`1024×1024`, `0°` front yaw, closed neutral lips, bare-faced/no glasses, `75–80%` fill on flat `#E5E7EB` `(229, 231, 235)` RGB) at **`octree_resolution=384`**, `steps=30`, `guidance_scale=5.5`, `max_faces=60000`:
  - **Measured:** `~2,253.8 MiB` peak allocated VRAM (`2,358 MiB` reserved), `62–63°C`, `94–98 s/head` (`1.09M` / `860k` raw -> `60,000` clean tris).
- **`Hunyuan3D-Paint` (`Option A`, `1024×1024` `xatlas` UV albedo):**
  - Install precompiled **`custom_rasterizer-0.1.0+torch260.cuda126-cp312-win_amd64`** wheel (avoids MSVC/CUDA compilation).
  - Instantiate `Hunyuan3DPaintPipeline` under `torch.set_default_dtype(torch.float16)`, enable `vae.use_slicing = True`, ignore `*.bin` (use `.safetensors` fallback), use passthrough delighting when inputs already have flat soft lighting, and run `mmgp` `profile=4` (`budgets={"*": 2200}`).
  - **Measured:** `~1,182.3 MiB` peak allocated VRAM (`2,084 MiB` reserved), `58–60°C`, `80–85 s/head`.
- **`TripoSR` Smoke Test (`fp16`, `mc_resolution=256`, `chunk=8192`):**
  - Pure-CPU `mcubes.marching_cubes` shim for `torchmcubes` avoids CUDA compilation; rotates Z-up/Y-forward to GLB Y-up (`-90°` around X); runs in `2–3 s` at `1,601 MiB` peak alloc.

### B. Blender 4.3.2 Geometry, Grafting & Rigging Recipes
Verified in `F:\byte-dev-img2-3d\scripts\graft_3d_heads.py` & `v95_patch_audit.md`:
- **Face-Protected Decimation:** Create `Face_Hero` vertex group (~28k–30k tris at 100%) and decimate (`COLLAPSE`) only back/interior hair (`head_after_decimate ~38k`). Weld coincident UV-seam vertices while preserving per-loop UVs.
- **Proportion Calibration:** Scale grafted head assembly (mesh + eyeballs + lids + brows + teeth + glasses) around head-base pivot (`0.86–0.87`), nudge `-3 mm` onto neck stub; verify `head_to_shoulder_ratio` (`Byte ~0.51`, `Dev ~0.39`).
- **Hidden Collar Seam & Normal Transfer:**
  - Hide joins strictly inside collars (`Byte_Necklace` / `Dev_CrewTee_Collar`); retract inner body throat (`-3.6 mm`) to eliminate protruding serrated triangles.
  - Put `Neck_Seam` (2–3 rings, pure-skin verts only) into a `DATA_TRANSFER` modifier (`Face Corner Data -> Custom Normals`, `POLYINTERP_NEAREST`) targeting a smoothed pure-skin reference shell *above* `Armature`, apply it, then feather `Neck`/`Head` weights (`0.3..0.7`).
  - Rebuilt `Byte_Necklace` by raycasting (`BVHTree`) underlying skin + blazer + trim (`max(r_raw, smooth(r_hits))`, `+2.5–2.8 mm` proud).
- **3D Mouth Cavity & Eyes:**
  - Slice lip-parting seam in `bmesh`, extrude dark-red cavity (`Roughness 0.75`), add `#F3EFE8` `Upper_Teeth` (`Head`), `Lower_Teeth` + `Tongue` (`Jaw`, tucked `+Y`/`-Z`), and `8` `vis_*` shape keys + `Jaw` bone (`10.2–11.7 mm` chin drop on `vis_3_ah`).
  - `UpperLid`/`LowerLid` assigned facial skin material with UVs moved to a clean solid cheek patch (`EYELID_SOLID_UV`); verify `0`-gap blinks (`-10.5` to `-13.2 mm` lid drop).
  - `Cornea Shell`: `Transmission Weight=1.0`, `IOR=1.38`, `Roughness=0.010`, `Coat Weight=1.0`, `Alpha=0.03`, `surface_render_method="BLENDED"`, `visible_shadow=False`; light-link `Eye_Specular_Key` exclusively to `Cornea`/`Eyeball`.
- **Rig Contract Parity:** Enforce `EDITORIAL_BONE_DIFF == []` (`33` bones) rather than generating 116-bone Rigify skeletons.

### C. Shading, Lighting & Fast EEVEE Next Rendering
- **Skin (`Byte_Head_Skin` / `Dev_Head_Skin`):** `Noise Texture` (`Scale=320–450`) -> `MapRange` (`0.48..0.62`) -> `Roughness`, `Specular IOR Level=0.30` (or `0.14` on neck), `Subsurface Weight=0.04` (`Scale=0.015`, `Radius=(1.0, 0.35, 0.25)`), `ShaderNodeAmbientOcclusion` (`Distance=0.03`, multiplied `0.08–0.20` into `Base Color`), `Neck_Blend` & `Sideburn_Tint` vertex attributes for seamless transitions.
- **Matte Fabrics & Hair:** `Byte_Blazer` (`Metallic=0.0`, `Roughness=0.75`, `Specular=0.23`), `Dev_Hoodie` (`Roughness=0.82`, low fleece bump `Distance=0.0018`, `Strength=0.06`), `Head_Hair` (`Roughness=0.56`, `Specular=0.22`, stretched `Noise` strand bump), `Smooth by Angle (35°)`.
- **Color & Studio Lights:** `AgX` + `AgX - Medium High Contrast`; `1.65 m` `5200K` area Key (`35–45°` elevation, `~30°` off-center); Rim scaled (`* 0.45`) to avoid white hair clipping.
- **Fast EEVEE Batch Render (`1080×1920`):** `use_raytracing=False`, `ao.samples=6`, `taa_render_samples=24`, JPEG Q96 -> **`0.522–0.596 s/frame`** (`900` frames in `~470–536 s` vs `~3,915 s`).

### D. Multi-Gate Adversarial Visual QA
- **Two-Gate Review:** Gate 1 (8-panel macro contact sheet: front, 3/4, `vis_1_smile`, `vis_3_ah`, closed-blink macro, `±15°` yaw, `-15°` pitch, `Face_Hero` wireframe + two-shot) before Gate 2 (animation pre-render stills + full output check).
- **Measurable Telemetry (`v95_summary.json`):** Lifting closeness from `81% -> 87% -> 93%` across 3 bounded loops required combining VLM visual inspection with exact JSON numbers (`head_to_shoulder_ratio`, `jaw_chin_delta_m`, `blink_lid_drop_m`, `min_z >= DESK_TOP_Z`, `editorial_bone_diff`).

---

## 3. Mandatory Design Rules for the New 3D Production Harness

1. **Enforce `F:\` Disk & Env Isolation:** All harness tools (`uv`, `llama-server`, Blender `BLENDER_USER_CONFIG`/`BLENDER_USER_SCRIPTS`, `HF_HOME`, `TORCH_HOME`, `TMP`/`TEMP`, artifacts) MUST stay on `F:\`. Never write caches or models to `C:\`.
2. **Exclusive GPU Lease + `Win32JobObject` + Thermal Guard:** Only one GPU consumer (Img23D, Coding LLM, VLM, or Cycles Bake) may hold the GPU lease at a time (`min_free_vram_mb >= 4000–4400`, `gpu_temp_c <= 82°C`). Run the persistent Blender IPC bridge with `CUDA_VISIBLE_DEVICES=""` (`0 MB` VRAM), and bind every child process (`blender.exe`, `llama-server.exe`, `img23d`) to a `Win32JobObject` (`KILL_ON_JOB_CLOSE`) to prevent zombie VRAM leaks.
3. **Hardened 6 GB Img23D Execution:** Enforce `mmgp` `profile=4` (`budgets={"*": 2200}`), `fp16`, `expandable_segments:True`, `vae.use_slicing=True`, `.safetensors` preference, and Windows IPv4 (`AF_INET`) for HuggingFace. Detect precompiled `custom_rasterizer` before enabling `Hunyuan3D-Paint`, falling back cleanly to Blender PBR / Cycles bake if absent.
4. **Bare-Asset Input Policy & Hero-Region Decimation:** Strip glasses/detachable props from Image-to-3D inputs and attach them as clean hard-surface sub-objects in Blender. Protect `Face_Hero` / focal regions with an inverted vertex group (`invert_vertex_group=True`) before any `DECIMATE` pass, and preserve per-loop UVs when welding seam doubles.
5. **Hidden Seams, Normal Transfer & Rig Parity Gates:** Never leave mesh joins on exposed surfaces; conceal seams inside collars/clothes/joints, apply `DATA_TRANSFER` custom normals above `Armature`, and enforce `<= 4` bone weights per vertex (`vertex_group_limit_total(4)`) plus exact skeleton parity checks when targeting an existing rig.
6. **Material & Color-Management Invariants:** Enforce `AgX` in render setups, `Non-Color` on Normal/Roughness/Metallic/AO maps, `Metallic=0.0` + `Roughness >= 0.70` on matte fabrics, `visible_shadow=False` on refractive corneas/glasses, and Light Linking on eye specular keys so they never wash out skin or fabrics.
7. **Posed & Macro Panels in VLM QA Contact Sheets:** Canonical static views alone miss blink sclera leaks, neck-turn creases, and mouth/tongue clipping. Contact sheets (`<= 1344×896` for 6 GB VLM) MUST include wireframe, UV layout, close-ups, and—for rigged/animated assets—deformed pose panels (`±15°` yaw, closed blink, open mouth).
8. **Bounded Loops + Monotone Checkpoint Rollback:** Cap visual/geometric repair loops at 3–4 iterations (`81% -> 87% -> 93%` shows diminishing returns after Loop 3) and persist the highest-scoring `.blend` checkpoint via `RunStore.record_qa()` so failed repairs never regress quality.
9. **Sequential API Calls & Rate-Limited External I/O:** Serialize `image-generator` requests (prevents HTTP `503`) and pace cloud uploads (`>= 5 s` w/ retry on `403`).
10. **EEVEE Fast-Path Defaults for Multi-Frame QA/Renders:** Default batch multi-frame EEVEE Next renders on RTX 4050 to `use_raytracing=False`, `ao.samples=6`, `taa_render_samples=24`, and JPEG Q96 intermediates (`~0.5–0.6 s/frame` vs `4.35 s/frame`).
