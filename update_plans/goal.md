# Goal: A Pro Raw Editor for Tone and Color Control (Sony-first)

_Written 2026-10-16. The market notes come from general knowledge up to mid-2026 and haven't been checked against current market data._

## Which app are pros moving to

Nothing has clearly overtaken Lightroom in raw market share. The tone and color migration is real but split between a few tools.

| App | Why photographers pick it for color and tone, especially with Sony raws |
|---|---|
| **Capture One** | The most common answer. Its Sony ARW rendering is considered cleaner and less "digital" than Adobe's. The Color Editor is the best in the category: smooth hue-range selection, a skin tone uniformity tool, and a refined Color Balance with 3-way and 5-way grading. Layers and masks are strong, and so is tethering. |
| **DxO PhotoLab** | Chosen for per-body and per-lens optical modules, and DeepPRIME XD3 raw denoising, which beats Adobe's at high ISO. Its ColorWheel is decent, but its color control is less deep than Capture One's. |
| **darktable** | A favorite of technical users. It uses a scene-referred, linear pipeline with Filmic/AgX tone mapping and Color Balance RGB. It's free, but its UX is rough. |
| **DaVinci Resolve (Photo page)** | A small but growing group of photographers uses it for its color science and node-based grading. |
| **Adobe itself** | Lightroom's Adaptive Profiles and Color Grading narrowed the gap, but many still find Sony skin tones and shadow color less controllable there. |

Capture One is the one most associated with "I left Lightroom for color on Sony files." Sony's quirks are the usual reason: a slight green-yellow skin skew, magenta in lifted shadows, and clipped-highlight color shifts.

## Features to build in

### 1. Pipeline foundations (what separates "pro" from "preset app")
- Linear, scene-referred, 32-bit float processing in a wide-gamut working space (Rec.2020, ProPhoto or ACES AP1). This is what makes exposure and white balance behave physically.
- A view transform or tone mapper (Filmic/AgX-style) with a soft highlight shoulder, so you don't depend on the old sliders.
- Highlight reconstruction that works per channel and keeps hue, so clipped Sony highlights don't go magenta or cyan.

### 2. Sony-specific color handling
- A camera profile engine with dual-illuminant matrices plus hue/sat maps, and a per-body default for each Sony model.
- A ColorChecker-based custom profile builder. This is a big differentiator, and few apps make it easy.
- Sony lossless/compressed ARW support, pixel-shift multishot merge (a7R V), and shadow banding and black-level correction.

### 3. Color tools
- A Color Editor with smooth falloff, working in a perceptual space (Oklab, JzAzBz or CAM16) rather than HSL. This is where most editors are weak.
- A skin tone uniformity tool.
- 3-way and 5-way color grading with luminance-aware ranges and hue-preserving saturation.
- A color match tool that takes a reference image or a ColorChecker.

### 4. Tone tools
- RGB and luma curves, a parametric curve, and a contrast tool that works in a perceptual space.
- Dodge and burn with luminosity masks.
- Local contrast and "clarity" that doesn't halo or shift color.

### 5. Masking and layers
- Luminosity, color and range masks with feathering, plus AI subject, sky and person masks.
- Gradient and brush masks, and layers with blend modes.

### 6. Analysis tools
- Waveform, RGB parade and vectorscope that update live, in a space you choose.
- Gamut warnings and soft proofing.
- Per-pixel readouts in both scene-referred and display-referred values.

### 7. Output
- HDR output (Ultra HDR / gain map, AVIF, JPEG XL), since display HDR is now mainstream.
- Film emulation: LUT import, grain, halation, and a negative-style tone response.

### 8. Performance and workflow
- A GPU-first pipeline with DirectX 12, Vulkan or wgpu on Windows, and 8K+ images that still scrub smoothly.
- Non-destructive history, sidecars, copy/paste and sync with auto-match, and a scripting API (Python or Lua).

## Where to differentiate

Most of the list above is table stakes. The openings are:

1. **Perceptual-space color tools** with a Capture One-quality UX.
2. **Easy custom camera profiling.**
3. **AI that suggests a color edit without baking it in**, so the result stays an adjustable set of sliders.

## UI direction

**Target: a Luminar Neo-style look, with controls and features at least as strong as Capture One.** The visual design follows Luminar's friendly, modern style. The feature set is never cut back to fit the look. (Updated 2026-10-16: this replaces the earlier Photomator-style target.)

### The Luminar-style layout
- **Mode tabs at the top:** Catalog, Looks (one-click presets with thumbnail previews) and Edit, plus Undo, a scopes toggle and an Export button.
- **The image sits in its own rounded, darker panel** in the centre, with a filmstrip along the bottom.
- **The right panel is a stack of rounded cards:**
  - a **layers strip** at the top (thumbnail per layer, plus an add button);
  - **category pills:** Essentials, Creative, Portrait, Pro, and **Edits**, which lists only the tools you've changed;
  - a **tool list** in the chosen category, with a dot on each tool that has been edited;
  - the **open tool card**, with Basic and Precision tabs, and Mask, Before and Reset actions on every tool.
- **Styling:** soft rounded corners, a charcoal base with slightly lighter cards, one blue accent for active states and slider fills, sliders that fill out from the centre, and an icon for every tool.

### How our tools map onto Luminar's categories
| Category | Tools |
|---|---|
| **Essentials** | Develop RAW, Light, Color, Detail and denoise, Optics |
| **Creative** | Film look, Grain and halation, LUT and mood, Glow |
| **Portrait** | Skin tone, Face and eyes, Portrait relight |
| **Pro** | Curves, Color editor, Color grading, Dodge and burn, Camera profile |

Each tool opens on its **Basic** tab, which has Luminar-level simplicity. The **Precision** tab holds the full Capture One-level controls, so the friendly look never limits depth.

### Materials (translucency and blur)
Use the frosted-glass materials built into Windows 11 (WinUI 3), but only where they can't affect color judgment.

- **Acrylic** (live frosted glass) goes on temporary, floating surfaces: the Ctrl+K search, menus, tooltips and dropdowns, and the floating tool panels in full-screen mode, where they hover over a blurred photo.
- **Mica** (a subtle wallpaper-tinted backdrop) goes on the top bar and window background.
- **No translucency on the main tool panel next to the photo.** A translucent panel picks up color from the image behind it (a blue sky tints it blue), which throws off judgment of white balance and color. Keep those surfaces solid and neutral.
- **A color-critical mode toggle** turns off all translucency and sets the UI around the image to neutral grey for precise color work.

Performance isn't a concern: blurring a panel-sized area costs the RTX 5080 a few hundredths of a millisecond per frame, well under 1% of the 16.7 ms frame budget at 60 Hz. The reason for limiting translucency is how human color perception works, not hardware.

### Reference landscape (as of mid-2026, not checked since)
- **Slickest UI:** Photomator and Darkroom (Mac and iOS only). They use native, fluid animation, keep panels minimal, and hide advanced controls until needed.
- **Most modern on Windows:** Lightroom (the cloud version, not Classic), Affinity (relaunched free by Canva in late 2025) and Luminar Neo, which looks slick but is shallow.
- **Powerful but dated or dense:** Capture One (cluttered tool tabs), DxO PhotoLab (an older-generation feel) and darktable (hundreds of modules).
- **The gap:** nothing on Windows pairs Capture One-level color depth with a Photomator-level UI. That's our positioning.

### Principles
- **The image comes first.** Panels collapse or float, and a full-screen edit mode is one keystroke away.
- **Progressive disclosure, not reduced capability.** Every Capture One-level control exists, but tools open in a simple view (the key sliders) and expand in place to the full precision controls: hue-range falloff, per-channel curves, numeric entry and mask refinement.
- **A neutral dark UI**, so the interface doesn't skew color judgment, with an optional mid-grey surround for critical work.
- **Speed is part of the look.** Previews update at a steady 60fps on the GPU, nothing lags while you drag, and transitions are instant.
- **Consistency.** Every tool follows the same slider, wheel, curve and mask interactions, so learning one teaches the rest.
- **Keyboard-first for pros.** It has a command palette (search any tool or action), customizable shortcuts and per-tool hotkeys.
- **Custom workspaces.** Users can arrange and save tool layouts like Capture One, but the defaults look clean and uncluttered.
- **Scopes and readouts on demand.** The waveform, vectorscope and gamut warnings are a toggle away, without permanent clutter.

## Target system: built for our machine, no legacy code

**Rule:** the app targets one known machine. There are no compatibility fallbacks, shims or "just in case" code paths for older hardware, older Windows versions or other GPU vendors. If a feature needs a modern API, use it directly.

> Trade-off, accepted on purpose: the app won't run well, or at all, on other PCs. If we ever distribute it, the minimum spec gets revisited then, not designed for now.

### The machine (checked 2026-10-16)
| Component | Spec | What it means for the app |
|---|---|---|
| CPU | Intel Core Ultra 7 265KF (Arrow Lake): 20 cores (8 performance + 12 efficiency), no hyperthreading, no integrated GPU | Build for AVX2, FMA and AVX-VNNI only. There's no AVX-512 on this chip, and no SSE-only fallbacks. Interactive work goes to performance cores; background jobs (thumbnails, previews, export) go to efficiency cores using Windows QoS / EcoQoS. |
| Main GPU | NVIDIA GeForce RTX 5080 (Blackwell, 16 GB) | This is the only render and compute target. Use Direct3D 12 with Shader Model 6.6+ (or Vulkan 1.3). There's no DX11 or OpenGL path and no CPU fallback renderer. AI masks and denoise use CUDA / TensorRT with FP16 / FP8 on the Tensor cores. |
| 2nd GPU | Intel Arc A380 | Not used for rendering. Always pick the RTX 5080 explicitly (the high-performance adapter), and write no multi-GPU code. It could take AV1 video encode later if needed. Keep every monitor plugged into the RTX 5080; a monitor on the A380 would force Windows to copy each frame between GPUs. |
| RAM | 64 GB | Cache aggressively: keep full-resolution float buffers, undo history and neighbouring images for instant switching all in memory. |
| Storage | Samsung 980 1 TB NVMe, plus 860 QVO 2 TB and 850 EVO 500 GB SATA SSDs | Catalog, preview cache and GPU shader cache live on the NVMe. The SATA drives hold the raw library and archive. |
| OS | Windows 11 Pro, build 26300, 64-bit | Windows 11 only, x64 only. No Windows 10 support, no 32-bit and no ARM64 builds. |
| Display | 2560×1440 at 60 Hz (as currently set) | Render through an FP16 (scRGB) swap chain with Windows Advanced Color, so the same path handles HDR or a higher refresh rate. Confirm the monitor's real max refresh rate and HDR support. |

### Explicitly out of scope (don't write code for these)
- DX11, OpenGL, WARP or software rendering fallbacks.
- AMD or Intel GPU compute paths (no OpenCL, ROCm or oneAPI), since CUDA and D3D12 cover everything.
- Older CPU instruction sets, and runtime CPU feature detection with multiple code paths.
- Windows 10, 32-bit, ARM64, and legacy UI stacks (GDI, WinForms, MFC). Use a modern UI stack such as WinUI 3 / Windows App SDK or a custom GPU-drawn UI.
- Older raw formats or cameras we don't shoot. Support starts with our Sony bodies and their current ARW variants.
- Legacy file and color handling (8-bit pipelines, non-color-managed display paths).

## Possible next step

Sketch the architecture: ARW decoding with LibRaw or rawler, OCIO for color management, and a GPU compute pipeline.
