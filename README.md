<p align="center"><img src="rerolled/branding/out/rerolled-banner.png" alt="RE-ROLLED" width="800"></p>

# RE-ROLLED

**Star Fox (Nintendo Switch 2) running natively on a Linux PC through static recompilation.**

RE-ROLLED is a fork of [SwitchRecomp by MZ Labs](https://github.com/SwitchRECOMP-Dev/Switch2RECOMP). SwitchRecomp
translates a game's ARM64 code to C once, compiles it into a native module, and runs it on a C runtime that
reimplements the console's OS services and GPU. This fork adds everything Star Fox needs on top of it: Ampere shader
features, Switch 2 display services, Eden's Vulkan renderer tuned for this game, and real NVIDIA DLSS for its upscaler.

The name is a nod to a certain piece of advice about rolling. Its sister project for Ocarina of Time is RE-HOOKED.

> **No game files are included or downloaded.** You need your own dump of a copy of Star Fox that you own. This
> project is not affiliated with or endorsed by Nintendo. *Star Fox* is a trademark of Nintendo.

## Status (2026-12-02; last release rerolled-v0.1.0)

Work in progress, tested on Linux only. Branch `starfox` holds everything; `main` follows upstream SwitchRecomp.

**Works**
- Boot, menus, title screen and the opening cinematics through the Venom descent, in handheld and docked mode.
- **Docked mode at 3840x2160**: the game's full docked pipeline. Its temporal upscaling network is replaced by
  **NVIDIA DLSS 4** (NGX, transformer preset K) fed with the game's own colour, depth, motion vectors and jitter.
- Upscaling chosen per GPU: DLSS on NVIDIA in docked cutscenes, AMD FSR 1 elsewhere on NVIDIA, and the game's own
  upscale pass on other GPUs. Ampere tensor-core ops (HMMA, LDSM, MOVM, HMNMX2) are lowered so that pass runs.
- 30 FPS cinematics and 60 FPS menus on an RTX 4090. The Switch 2 system counter runs at 31.25 MHz.
- Correct 4K output: the vi2 display services answer the game's display queries (max buffer resolution, refresh
  rate), each display event has its own slot, and the present crop is honoured.
- The volumetric fog and atmosphere render on NVIDIA as on AMD: the orange haze in the cockpit scenes, softly lit dust
  motes, no dark light-grid patches on skin.
- Ambient occlusion covers the whole frame. Shared-memory loads used to add a uniform register the instruction doesn't use,
  which broke the AO blur passes and left a translucent dark band over the bottom third of the picture in dialogue shots.
- Long runs stay up. A condition-variable wait set its has-waiter flag only after releasing the mutex, so a wakeup could
  be lost; the game's audio engine then deadlocked and its watchdog stopped the game after a minute (seen on a busy VM).
  Fixed: 18 runs of 15 minutes without a hang. Guest memory the renderer reads past the end of a mapping now reads as
  zeros instead of crashing the process.
- Controls and settings persist; save data is written.
- A launcher (PySide6) for mode, window size (1:1 or fullscreen), language, upscaler, DLSS model and quality, internal
  resolution, FPS limit and shadows. It keeps a log per run and swaps in a staged build on Play.

**Known issues**
- **Box-shaped artifacts with DLSS** in the top-down Venom descent, reduced by about two thirds. The terrain's motion
  vectors are correct for the terrain, but the picture there is mostly translucent dust and fog layers that barely move, so
  DLSS drags its history across their edges. The motion vectors are now scaled down where those layers dominate (a mask
  built from the HDR scene before and after them). What remains is mostly the first second after a camera cut: DLSS is not
  yet reset on cuts.
- **Intermittent garbage textures and geometry** (under investigation). In about one run in three on an RTX 4090, some
  cockpit materials show multicoloured 4x4-block garbage for the rest of the run, and character fur or meshes sometimes burst
  into stretched triangles for a scene. The texture addresses are the same as in clean runs, and reloading the texture
  cache doesn't clear it. Not seen on AMD (Radeon PRO V620, RADV) in over 40 runs, so it is specific to the NVIDIA driver
  or to that machine's timing.
- A trail of black rounded squares (a particle effect) in one cinematic shot.
- Banding in dark docked skies (8-bit store without dither).
- Blinking dashes on the title screen with the game's own upscale pass on NVIDIA only (AMD is clean; FSR is the
  default on NVIDIA there).
- The 30 FPS cinematic pacing currently depends on a small patch to the generated code, which is not in this repository
  because it contains generated game code. Without it cinematics run at about 20 FPS. A runtime-side fix (filling the
  engine's frame-timing records) is planned.
- Gameplay beyond the opening is barely tested. The Joy-Con 2 mouse mode (MOUSE TARGETING) is not emulated.

**Next:** the intermittent garbage textures and geometry; reset DLSS on camera cuts; the particle squares; a shader preload
with a progress bar in the launcher; dithered output; DLSS in handheld mode.

## What changed compared with SwitchRecomp

- `runtime/sm86.c`: Ampere ops lowered for Star Fox's shaders: tensor ops, half-precision ops (HFMA2 forms, HMUL2,
  HSET2), IDP.2A, `IMAD.WIDE` with constant-buffer operands, LDSM addressing, SURED/SUATOM 3D.
- `runtime/edenvk/`: Eden's Vulkan renderer:
  - Switch 2 block-linear (GOB) texture layout, 64 KB compression pages, bindless handle fixes, deferred instanced draws.
  - The docked frame pipeline: network skip, DLSS/FSR stand-ins, sRGB-correct raw stores.
  - NVIDIA NGX integration (`glue/edenvk_dlss.*`).
  - Many env-gated debug switches: frame traces, pixel picks, image dumps, constant-buffer dumps.
- `runtime/svc_ns2.c`: Switch 2 display (vi2) services: per-slot display events, `GetBufferMaxResolution`,
  `QueryDisplayRefreshRate`, crop handling.
- `runtime/svc_hid.c`, `main.c`, backends:
  - Controller style handling.
  - New ini options: `window_size`, `brand`, `splash_image`.
  - Window title shows DOCKED/HANDHELD and the upscaler in use.
  - F3 saves a marked screenshot and traces the next frame.
- `rerolled/`: the launcher, branding and screenshot metrics (below).

## Building (Linux)

Install the dependencies from [README.SwitchRecomp.md](README.SwitchRecomp.md) (SDL2, X11, GL, CMake, Ninja,
glslang) plus Boost headers.

1. **Eden renderer**, optionally with DLSS. Fetch NVIDIA's NGX SDK yourself; its use is under NVIDIA's licence and it
   is not part of this repository.
   ```sh
   cmake -S runtime/edenvk -B runtime/edenvk/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
         -DEVK_BOOST_INCLUDE=/path/to/boost [-DEVK_NGX_SDK=/path/to/ngx-sdk]
   ninja -C runtime/edenvk/build
   mkdir -p runtime/edenvk/lin
   cp runtime/edenvk/build/libedenvk.a runtime/edenvk/build/sirit/src/libsirit.a runtime/edenvk/lin/
   # with DLSS: also copy <ngx-sdk>/lib/.../libnvsdk_ngx.a into runtime/edenvk/lin/
   ```
2. **Runtime:** `python3 switchrecomp.py --build-runtime --target linux --backend x11 --cc gcc` (output in `bin/`).
3. **Game:** `python3 switchrecomp.py /path/to/StarFox -o StarFox`. The input folder holds `exefs/` and `romfs/` from
   your own dump. `README.txt` has the full steps.
4. In the game's `.ini`, set `renderer=vulkan` (the Eden route on Linux in this fork) and `docked=1` for TV mode.
5. **DLSS runtime:** put NVIDIA's `libnvidia-ngx-dlss.so.*` in `<game folder>/ngx/` (or point `SWR_DLSS_DIR` at it).

## Launcher and branding

```sh
python3 rerolled/launcher/rerolled_launcher.py /path/to/game-folder
```

- It writes the ini keys it manages and sets the runtime's environment switches.
- For the banner, icon and start-up splash, copy `rerolled/branding/out/*` to `<game folder>/branding/`.
- Convert the splash for the runtime: `magick rerolled-splash.png rerolled-splash.ppm`.
- The SwitchRECOMP start-up screen always plays first. The RE-ROLLED splash follows it.

`rerolled/branding/make_rerolled.py` regenerates the art. It renders an original low-poly ship with a small numpy
rasterizer; nothing in it comes from a game. It needs numpy and Pillow; the wordmark uses the Mona Sans font (SIL OFL).

## Test tools

- `rerolled/tools/subtitle_sharpness.py`: measures subtitle edge sharpness on 3840x2160 screenshots. It tells a sharp 4K
  frame (about 0.7) from a stretched 720p fallback frame (about 0.33).
- `rerolled/tools/box_lines.py`: counts the straight 1-px edges of the DLSS box artifacts.

## Credits and licences

- **SwitchRecomp by MZ Labs**: the recompiler and runtime this fork is built on. GNU AGPL v3 with the additional terms
  in [NOTICE.txt](NOTICE.txt): the startup screen and the credit stay. Discord: https://discord.gg/gdRaXmBTY
- **Eden** (https://git.eden-emu.dev/eden-emu/eden): the Vulkan renderer under `runtime/edenvk`, GPL-3.0-or-later.
  A runtime built with it is a GPL-3.0 work.
- **Lichii** (https://github.com/zortos293/Lichii, GPL-3.0): references for the Ampere-to-Maxwell lowering of the tensor
  ops and for Star Fox's upscaler inputs and display services.
- **Hookshot** (https://git.notrexed.dev/Hookshot/Hookshot, GPL-3.0): the NGX/DLSS integration flow this fork follows.
- **NVIDIA DLSS / NGX**: not included. The SDK and runtime are NVIDIA's, under NVIDIA's licence.
- Third-party components keep their own licences; see [NOTICE.txt](NOTICE.txt).

The upstream SwitchRecomp documentation is unchanged: [README.SwitchRecomp.md](README.SwitchRecomp.md) (building and
recompiling), [README.txt](README.txt) (player manual), [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md).
