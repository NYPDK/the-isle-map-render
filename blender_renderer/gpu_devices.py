"""
Cross-platform Cycles GPU device discovery and strict discrete-GPU selection.

Rules enforced:
- Configure compute backend strictly inside Python session preferences (never via
  global Blender CLI GPU flags and never persisting user preferences to disk).
- Auto-selects discrete GPUs only in priority order:
  OPTIX > CUDA > HIP > ONEAPI > METAL > CPU.
- Explicitly disables integrated GPUs (Ryzen/Raphael/Vega/Radeon Graphics/UHD/Iris
  or any GPU sharing the CPU device name) whenever a discrete GPU exists.
"""

from __future__ import annotations

import platform
from typing import Any

import bpy

BACKEND_PRIORITY: tuple[str, ...] = ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL")

IGPU_KEYWORDS: tuple[str, ...] = (
    "ryzen",
    "radeon graphics",
    "radeon(tm) graphics",
    "vega",
    "raphael",
    "uhd",
    "iris",
    "phoenix",
    "rembrandt",
    "cezanne",
    "renoir",
    "picasso",
    "barcelo",
    "mendocino",
    "strix",
    "granite ridge",
    "intel(r) graphics",
    "hd graphics",
)


def _get_cycles_prefs() -> Any:
    addon = bpy.context.preferences.addons.get("cycles")
    if addon is None:
        raise RuntimeError("Blender Cycles add-on is not available in this build.")
    return addon.preferences


def _try_set_backend(prefs: Any, backend: str) -> bool:
    try:
        prefs.compute_device_type = backend
        prefs.get_devices()
        return True
    except (TypeError, ValueError, RuntimeError):
        return False


def is_integrated_gpu(dev_type: str, dev_name: str, cpu_names: set[str]) -> bool:
    if dev_type == "CPU":
        return False
    low = dev_name.strip().lower()
    # Apple Silicon unified GPU on macOS Metal is the primary GPU, not a broken desktop iGPU.
    if dev_type == "METAL" and "apple" in low and platform.system() == "Darwin":
        return False
    if low in cpu_names:
        return True
    for cname in cpu_names:
        if cname and (cname in low or low in cname):
            return True
    for kw in IGPU_KEYWORDS:
        if kw in low:
            return True
    return False


def probe_cycles_devices() -> list[dict[str, Any]]:
    """
    Enumerate all Cycles devices across supported backends without saving user prefs.
    Returns a clean JSON-serializable list of device dictionaries with discrete/iGPU tags
    and the recommended default selection marked.
    """
    prefs = _get_cycles_prefs()
    prev_backend = str(getattr(prefs, "compute_device_type", "NONE"))

    raw_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    cpu_names: set[str] = set()

    for backend in BACKEND_PRIORITY:
        if not _try_set_backend(prefs, backend):
            continue
        for d in prefs.devices:
            if d.type == "CPU":
                cpu_names.add(d.name.strip().lower())
            key = (str(d.type), str(d.id))
            if key not in raw_by_key:
                raw_by_key[key] = {
                    "id": str(d.id),
                    "name": str(d.name),
                    "type": str(d.type),
                }

    # Ensure CPU is always listed even if no GPU backend succeeded.
    if not raw_by_key:
        _try_set_backend(prefs, "NONE")
        for d in prefs.devices:
            if d.type == "CPU":
                cpu_names.add(d.name.strip().lower())
            key = (str(d.type), str(d.id))
            if key not in raw_by_key:
                raw_by_key[key] = {
                    "id": str(d.id),
                    "name": str(d.name),
                    "type": str(d.type),
                }

    # Restore previous session backend cleanly.
    _try_set_backend(prefs, prev_backend)

    # Classify discrete vs integrated vs CPU.
    devices: list[dict[str, Any]] = []
    for entry in raw_by_key.values():
        dtype = entry["type"]
        dname = entry["name"]
        igpu = is_integrated_gpu(dtype, dname, cpu_names)
        discrete = (dtype != "CPU") and (not igpu)
        devices.append({
            "id": entry["id"],
            "name": dname,
            "type": dtype,
            "is_discrete": discrete,
            "is_integrated": igpu,
            "is_igpu": igpu,
            "use": False,
            "recommended": False,
        })

    # Determine recommended backend + discrete device(s) in strict priority order.
    recommended_backend: str | None = None
    for backend in BACKEND_PRIORITY:
        if any(d["type"] == backend and d["is_discrete"] for d in devices):
            recommended_backend = backend
            break

    if recommended_backend is not None:
        for d in devices:
            if d["type"] == recommended_backend and d["is_discrete"]:
                d["recommended"] = True
                d["use"] = True
    else:
        for d in devices:
            if d["type"] == "CPU":
                d["recommended"] = True
                d["use"] = True

    # Sort deterministically: recommended discrete first, then backend priority, then CPU/iGPU.
    prio_rank = {b: idx for idx, b in enumerate(BACKEND_PRIORITY)}
    prio_rank["CPU"] = len(BACKEND_PRIORITY) + 1
    devices.sort(
        key=lambda d: (
            0 if d["recommended"] else 1,
            0 if d["is_discrete"] else (2 if d["is_integrated"] else 1),
            prio_rank.get(d["type"], 99),
            d["name"],
            d["id"],
        )
    )
    return devices


def configure_cycles_device(
    scene: bpy.types.Scene,
    device_spec: str = "auto",
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Configure Cycles compute device for the current Blender session ONLY.
    Never persists user preferences. Prints every device and its enabled state.
    """
    scene.render.engine = "CYCLES"
    prefs = _get_cycles_prefs()
    probed = probe_cycles_devices()
    spec = (device_spec or "auto").strip()
    spec_low = spec.lower()

    chosen_backend: str = "NONE"
    chosen_ids: set[str] = set()
    use_gpu = False

    if spec_low == "cpu":
        chosen_backend = "NONE"
        use_gpu = False
        chosen_ids = {d["id"] for d in probed if d["type"] == "CPU"}
    elif spec_low == "auto":
        for backend in BACKEND_PRIORITY:
            discrete = [d for d in probed if d["type"] == backend and d["is_discrete"]]
            if discrete:
                chosen_backend = backend
                chosen_ids = {d["id"] for d in discrete}
                use_gpu = True
                break
        if not use_gpu:
            chosen_backend = "NONE"
            chosen_ids = {d["id"] for d in probed if d["type"] == "CPU"}
    else:
        # Match explicit device ID first, then exact name, then unique substring.
        matched = [d for d in probed if d["id"] == spec]
        if not matched:
            matched = [d for d in probed if d["id"].lower() == spec_low or d["name"].lower() == spec_low]
        if not matched:
            matched = [d for d in probed if spec_low in d["id"].lower() or spec_low in d["name"].lower()]
        if not matched:
            avail = ", ".join(f"{d['id']} ({d['name']})" for d in probed)
            raise RuntimeError(f"Requested Cycles device {spec!r} not found. Available: {avail}")
        # If multiple backends expose the same physical GPU name, prefer highest-priority backend.
        target = matched[0]
        if target["type"] == "CPU":
            chosen_backend = "NONE"
            use_gpu = False
            chosen_ids = {target["id"]}
        else:
            chosen_backend = target["type"]
            use_gpu = True
            chosen_ids = {target["id"]}
            if target["is_integrated"] and verbose:
                print(
                    f"[GPU] WARNING: Explicitly requested integrated GPU {target['name']!r}; "
                    "integrated GPUs may be unstable under Cycles HIPRT."
                )

    if not _try_set_backend(prefs, chosen_backend):
        raise RuntimeError(f"Failed to activate Cycles backend {chosen_backend!r}")

    # Collect CPU names from current prefs to double-check iGPU exclusion at activation time.
    cpu_names = {d.name.strip().lower() for d in prefs.devices if d.type == "CPU"}
    active_devices: list[dict[str, Any]] = []
    live_devices: list[dict[str, Any]] = []

    for d in prefs.devices:
        igpu = is_integrated_gpu(str(d.type), str(d.name), cpu_names)
        discrete = (d.type != "CPU") and (not igpu)
        if use_gpu:
            enable = (str(d.type) == chosen_backend) and (str(d.id) in chosen_ids)
            if spec_low == "auto" and igpu:
                enable = False
        else:
            enable = (d.type == "CPU")
        d.use = enable
        rec = {
            "id": str(d.id),
            "name": str(d.name),
            "type": str(d.type),
            "use": bool(d.use),
            "is_discrete": discrete,
            "is_integrated": igpu,
            "is_igpu": igpu,
        }
        live_devices.append(rec)
        if d.use:
            active_devices.append(rec)

    if use_gpu and not active_devices:
        raise RuntimeError(
            f"Cycles GPU backend {chosen_backend!r} enabled zero devices for request {device_spec!r}."
        )

    if chosen_backend == "HIP" and hasattr(prefs, "use_hiprt"):
        prefs.use_hiprt = True

    scene.cycles.device = "GPU" if use_gpu else "CPU"

    if verbose:
        print(f"=== Cycles Device Selection (backend={chosen_backend}, mode={scene.cycles.device}) ===")
        for rec in live_devices:
            tag = "DISCRETE" if rec["is_discrete"] else ("IGPU" if rec["is_integrated"] else "CPU")
            print(
                f"  type={rec['type']:6s} use={str(rec['use']):5s} kind={tag:8s} "
                f"name={rec['name']!r} id={rec['id']!r}"
            )

    # Refresh probed list with final `use` flags for telemetry events.
    active_id_set = {d["id"] for d in active_devices}
    for d in probed:
        d["use"] = d["id"] in active_id_set

    return {
        "backend": chosen_backend,
        "compute_device": scene.cycles.device,
        "active_devices": active_devices,
        "devices": probed,
    }


def configure_cycles_render_settings(
    scene: bpy.types.Scene,
    width: int,
    height: int,
    samples: int,
    exposure: float,
    look: str = "AgX - Medium High Contrast",
    max_bounces: int = 10,
    persistent_data: bool = True,
    use_gpu: bool = True,
    color_mode: str = "RGB",
    texture_limit: str = "2048",
) -> None:
    """Apply high-fidelity, seam-free Cycles orthographic render settings."""
    scene.render.engine = "CYCLES"
    prefs = _get_cycles_prefs()

    # Cap GPU texture allocation cleanly so VRAM and host RAM stay well within limits.
    if texture_limit and texture_limit != "OFF" and hasattr(scene.cycles, "texture_limit_render"):
        scene.render.use_simplify = True
        try:
            scene.cycles.texture_limit_render = texture_limit
        except Exception:
            pass
    else:
        scene.render.use_simplify = False

    scene.cycles.samples = max(1, int(samples))
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.012 if samples >= 64 else (0.016 if samples >= 40 else 0.024)
    if hasattr(scene.cycles, "adaptive_min_samples"):
        scene.cycles.adaptive_min_samples = max(12, min(samples, samples // 3))

    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    if hasattr(scene.cycles, "denoising_prefilter"):
        try:
            scene.cycles.denoising_prefilter = "ACCURATE"
        except Exception:
            pass
    if hasattr(scene.cycles, "denoising_use_gpu"):
        try:
            has_oidn_gpu = bool(use_gpu and hasattr(prefs, "has_oidn_gpu_devices") and prefs.has_oidn_gpu_devices())
            scene.cycles.denoising_use_gpu = has_oidn_gpu
        except Exception:
            scene.cycles.denoising_use_gpu = False

    scene.cycles.max_bounces = max_bounces
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 6
    scene.cycles.transmission_bounces = 8
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 32
    scene.cycles.sample_clamp_direct = 12.0
    scene.cycles.sample_clamp_indirect = 8.0

    # Keep pixel filtering consistent across tile borders (Blackman-Harris 1.5px).
    if hasattr(scene.cycles, "pixel_filter_type"):
        try:
            scene.cycles.pixel_filter_type = "BLACKMAN_HARRIS"
            scene.cycles.filter_width = 1.5
        except Exception:
            pass

    # Disable spatial tiling overhead for 1K/2K tiles on 16GB discrete GPU.
    if hasattr(scene.cycles, "use_auto_tile"):
        scene.cycles.use_auto_tile = False

    scene.render.use_persistent_data = bool(persistent_data)
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = color_mode
    scene.render.image_settings.color_depth = "8"
    if hasattr(scene.render.image_settings, "compression"):
        scene.render.image_settings.compression = 15

    # Disable compositor / screen-space effects that would cause seams across tiles.
    scene.use_nodes = False

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = look
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = float(exposure)
    scene.view_settings.gamma = 1.0
