<img align="right" src="assets/octane-icon.png" width="84" alt="Octane Photo">

# Octane Photo for Windows

A GPU-accelerated RAW editor for Windows 11, built around Sony files and the NVIDIA RTX 5080. Adjust tone and colour, try a film look and export several versions from one original.

[Download source ZIP](https://github.com/chromedome77/octane-photo/archive/refs/heads/main.zip) · [Run](#run) · [Target system](#target-system) · [Interface](#interface) · [Test notes](#verified-2026-10-16)

> Development is paused. I plan to resume work, with no date set.

![Octane imports a working copy, keeps edits separate and exports a new file. Your original stays untouched.](assets/workflow.svg)

## Try one photo

1. Drag a RAW file or JPEG into the **Media Pool**. Octane opens a working copy.
2. Adjust exposure, then open **Effects** and try [film emulation](#film-emulation-effects-tab). [Crop](#cropping-keeps-the-original) the frame without losing the edges of the original.
3. Review the image in [Output Check](#output-check-and-ai-suggestions). Pick an [export colour space](#export-colour-space) and choose **Save** in the Export drawer. For an HDR display, see [HDR export](#hdr-export).

Processing runs locally by default. If you enable **Cloud AI** in Output Check, a 1024 px preview goes through your Codex login. [iCloud upload](#upload-to-icloud) is a separate tool.

The [project plan](update_plans/goal.md) describes where the editor is headed.

## Run

- **Installed build:** run `dist\Octane\Octane.exe` (copy the whole `Octane` folder anywhere). Needs the WebView2
  runtime (ships with Windows 11) and the NVIDIA driver.
- **From source:** `python -m venv .venv`, `.venv\Scripts\python -m pip install -r requirements.txt`, then `Octane.bat`.
- **Build the exe:** `.\build.ps1` (PyInstaller, one-folder build).
- Options: `--data-dir <folder>` (library location), `--browser` (use the default browser instead of the window), `--debug`.

The library (imported working copies, edits, previews) is stored in `%LOCALAPPDATA%\Octane\Library`.
Removing photos (and reverting AI edits, removing a LUT, an AI model or a GPU engine) happens at once, without a
dialog: a slim bar drops from the window's top edge with the name and **UNDO** for 8 seconds (hover pauses it;
Ctrl+Z undoes too). Removed photos wait in the library's `.trash` folder until then, and it is emptied at start.

Originals are never modified. In the Export drawer, **Save** puts the file in `Pictures\Octane_Exports` (the
Windows Pictures folder, wherever it lives; the first Save creates the folder) and never overwrites: a second
copy is saved as `name (2)`. **Save As…** opens the Windows Save dialog for any folder and name. The top bar's
**Save | Save as** (Ctrl+S / Ctrl+Shift+S) does the same for the current photo without opening the drawer, in the
drawer's single-photo format (Fine colour or Fine B&W unless another one is picked there), and a slim notice says
where it went; **Deliver** opens the drawer for filmstrips, collages and the other formats.

**Importing** (drag-and-drop, Import photos…, USB / card): the viewer opens the first new photo as soon as it
is in, even when another photo is open (a RAW rather than its paired JPEG), and the Media Pool scrolls to it. A
photo already in the library is skipped, and then the viewer shows that copy.

**What it opens:** camera RAWs and JPEG, plus PNG, TIFF, GIF and PDF. These are display-referred like a JPEG
(standard view, no RAW baseline exposure) and open at full resolution, so 100% zoom shows their own pixels: 16-bit
PNG and TIFF keep 16 bits, a 32-bit float TIFF is read as linear light, and transparent areas show on white. An
embedded matrix ICC profile (Adobe RGB, ProPhoto, Display P3, grey gamma) is converted in every format, JPEG
included (within one 8-bit level of LittleCMS), and a CMYK JPEG or TIFF with a profile goes through LittleCMS. A
camera JPEG shot in Adobe RGB mode usually has no profile, only EXIF ColorSpace Uncalibrated (0xFFFF) with
InteropIndex R03 (a DCF option file, `_DSC` names): that exact pair is read as Adobe RGB (1998), also within one
level of LittleCMS. Other sRGB and untagged files are read as sRGB, as before; the File panel's Profile line names
the embedded profile, or says the colour space came from EXIF. A GIF opens its first frame.
A PDF opens its first page, drawn once by Windows' own PDF engine at 300 dpi, or at the resolution of its largest
picture when that is higher (a photo saved as a PDF keeps every pixel); the drawing is kept beside the original
as `pdf_page.png`.

## How it works

The editor UI runs in WebView2. RAW processing has two stages, and the colour stage is a single GPU shader
used in two places, so what you see while editing is what you export.

| Stage | Where | What |
|---|---|---|
| Base | `engine.py` (CPU, cached in RAM) | LibRaw decode in white-balanced camera space (highlight mode *Ignore*, no clipping) → hue-preserving highlight reconstruction → **camera profile** (`camera_profiles.py`, see below) to **linear Rec.2020, 32-bit float, scene-referred** → baseline exposure → colour noise reduction and luminance NR detail/contrast → **healing spots** (`heal.py`, see *Masks and healing*) → chromatic aberration → lens vignetting → lens distortion → Transform (perspective, aspect, scale, offset; constrained to the frame) → rotate → crop → scale → **detail layers** (fine / medium / large log-luminance detail from edge-aware filters, dark-channel haze transmission and airlight) |
| Develop | `develop.wgsl` on the RTX 5080 | **masks** rasterised per pixel → sharpening (+ masks' sharpness and noise) → dehaze → calibration → white balance (CAT16) and exposure → texture / clarity / midtone detail → B&W mixer → tone zones → perceptual contrast → Oklab colour stage (colour mixer, point colour, skin, defringe, saturation / vibrance, grading, masks' colour) → post-crop vignette → **halation and glow** (from the film map, see *Film emulation*) → AgX view transform (blended with the **negative film response**, or an **S-Log3 LUT** in its place) → lift / gamma / gain, contrast / pivot, colour boost → parametric curve → point curves → **display LUT** → grain. Masks' sliders join the global ones at each stage |

The GPU stage runs through WebGPU and wgpu (D3D12 / Vulkan compute on the RTX 5080), not CUDA: those are the APIs
the goal names for rendering, and the same shader then serves preview and export. The base stage (LibRaw decode,
NumPy/OpenCV) is the CPU part; a base refresh takes about 0.2–0.4 s, and only base-stage settings trigger one.

- **Live preview:** the editor fetches the float base once per base change (`/api/base`, 8 float16 channels) and
  runs `develop.wgsl` in WebGPU every frame (about 3–5 ms for a 1200 px preview in WebView2). Colour, tone,
  sharpening and effects sliders never go back to the server. Base requests are coalesced (one in flight; the latest
  settings are fetched when it lands) and colour edits stay live on the previous base meanwhile. `gpu-preview.html`
  holds this runtime, plus GPU scopes, pixel probes and Looks thumbnails.
- **Renders and exports:** `gpu_engine.py` runs the same `develop.wgsl` through wgpu-native, in 2048 px tiles with
  an 8 px overlap (sharpening reads neighbours), so sensor size is not limited by GPU buffers. Preview and export
  were checked to match pixel for pixel (within one level of dither), including sharpening and the detail-layer tools.
- The shader's `// @param` comments define the parameter layout; the JS and Python runners both parse them, so the
  three cannot drift apart.

### Pipeline details

- **Highlight reconstruction:** a channel that hit its ceiling is rebuilt from the chroma of nearby unclipped bright
  pixels (pull-push fill), so clipped Sony highlights keep their hue instead of going magenta. *Highlight rebuild* at
  0 clips to neutral white instead.
- **Tone mapper:** AgX (Troy Sobotka's) with a movable white point (default +5 EV above mid grey; 6.5 EV reproduces
  Blender). *AgX Punchy* adds the punchy look. JPEGs default to a standard display-referred transform.
- **Tone zones:** blacks, shadows, highlights and whites are exposure changes per EV band around mid grey, applied as
  a luminance ratio, so hue and chroma are kept. **Contrast** is a power curve about mid grey in log space.
- **Colour (Oklab LCh):** colour editor with 8 hue bands and smooth falloff, plus one custom range (centre, width,
  falloff, eyedropper, mask view). Saturation and vibrance act on chroma (vibrance spares skin). **Skin tone
  uniformity** pulls hue toward the range centre and saturation and lightness toward the local average.
  **3-way grading** with wheels, per-zone luminance, a global tint, balance and blending.
- **Curves:** a free point curve (up to 8 points; click to add, drag, double-click to remove) for RGB, R, G, B and
  luma (brightness only), plus Lightroom's parametric curve (highlights, lights, darks, shadows with three split
  points), on the display image after the tone mapper. Older five-point curves are converted on load.

### Lightroom tools

| Panel | Controls |
|---|---|
| Basic | Color temp, tint, exposure, contrast, highlights, shadows, whites, blacks, **texture, clarity, dehaze**, vibrance, saturation, auto |
| Tone curve | Point curve (RGB / R / G / B / luma), parametric curve with splits |
| Color mixer | Hue, saturation, luminance for 8 bands |
| Point color | Eyedropper, centre, width, falloff, hue / saturation / luminance shift, mask view |
| Color grading | Shadows / midtones / highlights wheels, per-zone luminance, global, blending, balance |
| Detail | Sharpening amount, radius, detail, masking; noise reduction luminance (+ auto), detail, contrast; colour, detail, smoothness |
| Lens corrections | Distortion, vignetting + midpoint, chromatic aberration (red/cyan, blue/yellow), defringe (purple, green) |
| Transform | Vertical, horizontal, aspect, scale, X / Y offset (auto-constrained) |
| Effects | Post-crop vignetting (amount, midpoint, roundness, feather, highlights), grain (amount, size, roughness) |
| Calibration | Shadows tint, red / green / blue primary hue and saturation |
| Crop | Ratio presets, lock aspect, numeric left / right / top / bottom, angle, on-viewer crop |
| Profiles, presets | Camera profiles (below), film looks with previews |

**Lightroom's RAW defaults:** camera RAW photos start at Sharpening 40 / Radius 1.0 / Detail 25 and Color noise reduction 25 (Detail and Smoothness 50): demosaiced sensor data is soft and has colour speckle until these are applied, while camera JPEGs are already processed, so they start at 0. Reset returns a RAW photo there; switching the Detail section off still means none of either. When the app first starts after each of these changes, existing RAW photos still at 0 for that setting are moved to the default once (photos with an AI layer, or with that section switched off, are left alone). Colour NR costs about 0.25 s per preview and 0.6 s on the first zoom of a 24 MP RAW.

Plus DaVinci Resolve-style primaries (lift, gamma, gain, contrast with pivot, midtone detail, colour boost), skin
tone uniformity, black & white mixer, masks (brush, gradients, luminance and colour ranges, AI subject, sky and
person) with dodge and burn, healing, AI tools and frames. Not built yet: adjustment layers with blend modes, red eye,
upright auto-detection.

### Masks and healing

The **Masks** tab of the Inspector holds Lightroom's local tools: masks with their own sliders, and the Remove tool
(heal and clone). Both are vector data in the recipe (`masks`, `spots`; schema in `local_edits.py`), stored in the
coordinates of the **uncropped, unrotated photo**: x and y run 0..1 across its width and height, sizes are fractions
of its long edge. Crop, straighten, perspective and lens distortion never move them; undo covers every change and
*Apply crop* versions keep them.

- **Masks.** Each mask has components: **brush** strokes, **linear** and **radial** gradients, **luminance** and
  **colour ranges**, and AI **subject**, **sky** and **person** selections, each one added, subtracted or intersected
  (the *Add…*, *Subtract…* and *Intersect…* menus under a mask's components, or the mode menu of each component), and
  each invertible. The whole mask can be inverted, hidden, renamed and scaled by
  *Amount* (0–200 %). Its sliders are Lightroom's local set: exposure, contrast, highlights, shadows, whites, blacks,
  temperature, tint, texture, clarity, dehaze, saturation, sharpness (below 0 softens), noise and colour (hue and
  amount). Like Lightroom they are offsets added to the photo's own sliders where the mask covers it, inside the same
  scene-referred stages, before the view transform. *Effect* presets set them all at once.
- **Brush.** Size (radius in photo pixels), feather, flow and density, plus **Auto Mask**, which keeps a stroke to
  colours like the ones under the brush centre when it was painted (compared with fine luminance detail removed, so
  noise doesn't speckle it and every resolution agrees). Strokes build up with flow until they reach their density;
  erase strokes take coverage away. Brushes **A** and **B** and **Erase** keep separate settings.
- **Dodge and burn** are brush presets on the same system: *Dodge* / *Burn* make a mask at exposure ±0.35 EV and pick
  Brush B (soft, flow 20), so strokes build up gradually.
- **Luminance range.** Selects by tone: 0 is black and 100 white as the photo shows them (its global Exposure and view
  transform applied to the pixel's luminance, as CIE L*). Drag the ends of the range on the tone ramp, or between
  them to move it; *Smoothness* fades the selection out over up to 30 beyond each end. The **eyedropper** (on when
  the component is made) takes a click's tone ±5 or a dragged area's whole range; `Shift` widens the range.
- **Colour range.** Selects by colour: click a colour with the eyedropper, drag over an area to take its spread too,
  `Shift`+click to add colours (up to 5; click a swatch to remove one). Colours are compared by chromaticity (Oklab
  a and b over L, the same at any exposure, so the light and shaded sides of a colour are selected alike) plus a
  little lightness; *Refine* sets how far a colour may be from the picked ones, *Smoothness* how gradually it fades.
  Both ranges compare the unedited base with its fine texture smoothed out (the same blur Auto Mask uses), so noise
  does not speckle them and the preview, a zoomed region and exports agree. The overlay shows while the eyedropper
  is on.
- **Subject, sky and person (AI).** The model runs once on the uncropped photo as the engine has it (healing and AI
  layers included) and the result, an 8-bit mask up to 2048 px, is stored beside the original as
  `mask-<ref>.png`; the component points at it by `ref` (a hash of its content, so undo always finds the version it
  had). Edges are snapped to the photo's own with a guided filter (the 320 px sky and person models' wide edges are
  steepened first, then snapped again more finely, which keeps narrow gaps such as between an arm and a body free
  of grey halos). *Update* finds it again, e.g. after an AI edit.
  Each kind uses its own optional model, downloaded (with a prompt) the first time that kind of mask is made; see
  *AI tools*. *Bake crop into new photo* resamples the mask into the new photo's frame; versions copy it.
- **Healing (Remove).** Click a blemish for a round spot, or paint over it for a brushed one. A source is found
  automatically: candidates around the spot are scored on how well their surroundings match the spot's surroundings
  along its edge (with the average difference removed, since healing matches colour and light there anyway),
  avoiding busy areas and overlap. Drag the dashed source to choose another, or press `/` for the next best.
  *Heal* is gradient-domain (Poisson) blending: source texture plus a membrane that matches the destination along the
  edge, solved in a soft log space on a small multigrid, so texture comes from the source and colour and brightness
  from the destination's edge. *Clone* copies exactly. Size, feather and opacity apply to the selected spot.
  Spots run in the base stage, part of the base key, so the preview, the zoomed full-resolution region and exports
  all heal from the same data. *Content-aware remove (AI)* opens the LaMa **Remove area** tool rather than
  duplicating it.
- **How masks render.** `develop.wgsl` draws every mask per pixel from the recipe's data (packed into its own storage
  buffer by `buildMasks()` in `gpu-preview.html` and `local_edits.pack_masks()` for exports; the two produce
  identical buffers). `engine.geometry_params()` describes the framing, and the shader runs it backwards per output
  pixel: crop box, inverse straighten and perspective homography, lens distortion remap. So the preview, a zoomed
  native-resolution region and export tiles draw the same mask. Ranges are worked out per pixel from the base; AI
  masks are the only stored rasters: they ride in the same buffer (three 8-bit samples per float) and are sampled
  bilinearly through that mapping. The preview fetches them from `/api/assets/<id>/mask/<ref>`, exports read the
  files. The pixel readout's probe also returns what the ranges compare, so the eyedropper picks exactly what the
  shader selects.
- **On the photo.** Pins mark each mask (click to select, hover to see it), gradients have small handles (the dark
  one rotates a radial gradient), the brush shows its size and feather, and spots show their source with an arrow.
- **Keys:** `K` brush, `M` linear, `Shift+M` radial, `Q` heal / clone, `O` overlay, `Shift+O` overlay style (red
  tint or grey mask), `H` hide pins, `[` `]` size, `Shift+[` `]` feather, hold `Alt` to erase, `/` new source,
  `Delete` removes the selected spot or mask, `Esc` / `Enter` leave the tool. Hold `Space` to pan while a tool is on.
- **Looks, presets, copy and paste** leave a photo's masks and spots alone. *Reset all adjustments* clears them
  (undo brings them back). The section switches turn all masks, or all healing, off and on again. *Bake crop into
  new photo* bakes the healing into the new photo and moves the masks into its frame.

### Camera profiles and the ColorChecker builder

A camera profile turns white-balanced camera RGB into the linear Rec.2020 working space, before every other tool.
It lives in the base stage, so it reaches the live preview (it is part of `G.baseKey`) and exports alike. The editor
caches the decode in camera space, so switching profiles never re-decodes the RAW.

- **Profiles work like DNG profiles.** A profile has one or two *calibrations*. Each one stores the colour
  temperature it was measured at, a forward matrix (white-balanced camera RGB → Rec.2020, neutral preserving) and an
  optional **hue/sat map**. With two calibrations (for example tungsten and daylight), matrix and map are blended by
  the shot's colour temperature in mired, the way DNG blends ColorMatrix1 and ColorMatrix2. The shot's temperature
  comes from its as-shot white balance, via the body's colour matrix. The tool shows it, for example
  "shot at 6320 K … dual 2837 K / 6432 K, 1% / 99%".
- **The hue/sat map works in Oklab LCh.** For each hue (36 nodes) it holds a hue shift, a chroma scale and a
  lightness scale. It fades in with relative chroma, so neutrals are never touched, and it doesn't depend on
  exposure. It adds about 1 s to a 24 MP export.
- **Per-body default:** each camera model has a body default. Out of the box it is **Octane Standard**, the body's
  Adobe D65 matrix. That is the same rendering as before, so existing edits look unchanged. For Sony bodies in
  `SONY_BODIES` (the ILCE-7C so far) the matrix is pinned in the code, so a LibRaw update can't change it. Any
  profile can be made the default for its body; photos set to *Body default* (`cameraProfile: 'auto'`, the recipe
  default) follow it.
- **Recipe field:** `cameraProfile` is `'auto'` (body default), `'standard'`, or a profile ID. It is validated in
  `validate_recipe`. A profile made for another body is refused with a clear message.
- **Storage:** profiles are JSON files in `<library>\profiles\` (`defaults.json` maps camera model → profile).
  Deleting a profile puts the photos that used it back on their body default. AI layers keep the profile they were
  made with.

**Building a profile from a ColorChecker** (Inspector → RAW → **Camera Profile**):
1. Shoot an X-Rite / Calibrite **ColorChecker Classic** (24 patches) in RAW, evenly lit and not clipped. Import it.
2. Click **Place grid**, then drag the four corners onto the outer corners of the patch area (drag inside the grid to
   move it). Orientation doesn't matter: all 8 placements are tried and the best fit wins.
3. Click **Measure chart**. Octane samples each patch in camera space (trimmed means, without highlight rebuild,
   with the photo's crop and lens corrections), then fits the matrix:
   - It skips clipped patches and flags uneven ones.
   - It fits the illuminant's white point together with the matrix, because the grey patches aren't perfectly
     neutral (White 9.5 is b* +2.9).
   - It minimises **CIEDE2000** against X-Rite's post-2014 reference L\*a\*b\* (D50) values. A Levenberg–Marquardt
     fit starts from a weighted least-squares guess.
   - With **Fit a hue/sat map** on, it then fits the map to what the matrix leaves. The map is kept only if it cuts
     the mean error by at least 3%.
4. The report shows **ΔE 2000 for every patch** as a 6 × 4 swatch grid (reference vs. the profile's rendering, green
   under 2, amber under 4). It also shows the mean, max (and which patch), the matrix-only mean, the chart's colour
   temperature and the matrix. The grid cells on the photo get the same colours.
5. **Save** as a new profile, or add the fit to an existing profile of the same body. A fit 25 mired or more away
   from the profile's only calibration makes it dual-illuminant; a closer one replaces the nearest calibration. Tick
   *Use on this photo* or *Make it the default*. Saved profiles can be picked per photo in the Profile menu, reopened
   with **Report**, or deleted.

No measured second illuminant ships for any body. To make the ILCE-7C default dual-illuminant, shoot the chart under
tungsten and under daylight and save both into one profile.

## Interface

Modelled on the DaVinci Resolve Photo page:

- **Top bar:** Media Pool / Effects / Photo Album toggles, project title, undo and redo, Ctrl+K search,
  colour-critical mode, Import, USB, AI, Save | Save as, Metadata, Inspector.
- **Media Pool** (left): the library as a thumbnail grid. **Effects** swaps it for the Looks library, each look
  rendered on the current photo on the GPU. **Photo Album** fills the window with the grid; a click opens a photo in
  the Photo page (Ctrl/Shift-click selects).
- **Viewer:** zoom and file name above; crop, compare, full-screen, **Auto Balance** (white balance from neutral areas
  + auto exposure), look picker and reset below; an EXIF strip (ISO, shutter, aperture, focal length, body, lens).
  **Zooming stays on the GPU:** past the preview's resolution the viewer fetches just the visible region at native
  resolution (`/api/base` with `region`), cut from a full-resolution base the engine builds once per photo and
  setting, and develops it with the same shader over the preview. Sliders stay live at 100%; panning or zooming
  fetches a new region once the view settles (wheel ticks are coalesced). On a 24 MP A7C file: first zoom ~1.5 s
  (~3.3 s if the RAW has not been decoded at full size yet), then ~0.2 s per pan, ~4 ms per slider redraw. The
  full-resolution RAW decode is cached as well, so exports and the CPU fallback re-use it.
- **Crop ratios** (Source Cropping and the crop bar): **Custom** and Instagram's **Original** (the photo's own shape,
  held between 4:5 and 1.91:1), **1:1**, **4:5** and **16:9** (with the 1080 px target size and a warning when the crop
  is smaller) are buttons up front; **More ratios** opens a curtain with As shot (exact shape), **photo / print** 3:2, 4:3, 5:4, 7:5, 14:11, 16:10, 16:9, Letter, A-series √2; **panorama / cinema** 2:1, 2.39:1,
  65:24 (XPan), 3:1. Print and panorama ratios follow the photo's orientation; ⇄ (or X while cropping) swaps.
  Dragging a corner, an edge or a new box in the viewer holds the ratio; switching ratio keeps the crop's centre and size.
- **Inspector** (right): **RAW / Photo / Effects / File** tabs with the scopes on top. A **search box** (Ctrl+F)
  above the tabs filters the Inspector to the sections whose name, controls or synonyms match ("wb", "sharp",
  "hue sat", "vignette"), across all four tabs, opening the matches; Esc or a tab click brings the tab back. Every section collapses
  (chevron, click the header bar), has a red **enable switch** (switching off stashes its values in the recipe and
  restores them when switched back on) and a **reset**. Rows are Resolve-style: right-aligned label, slider, value
  box (type a value, or drag on it to scrub; Shift for fine) and a per-row reset (or double-click the label).
- **Scopes:** a Lightroom-style histogram (red, green and blue overlaid additively, smoothed, with shadow and
  highlight clipping triangles), waveform, RGB parade and an Oklab vectorscope with a
  skin-tone line, in display or scene (log, −8…+4 EV) space; gamut and clipping overlays; a readout of scene-linear,
  EV, display and OkLCh values under the cursor. All computed on the GPU.
- **Page bar:** Media (import, Ctrl+Shift+I), Photo Album (G), Photo (E or D), Deliver (export, Ctrl+Shift+E).
- **Keys** (Lightroom Classic's, wherever Octane has the feature; the tooltips and the Ctrl+K list show them too):
  - *Pages and panels:* E or D Photo page, G Photo Album, L Looks, F full-screen viewer (Esc leaves), Tab hides both
    side panels and brings them back (in full screen it floats the Inspector over the photo; while a control has
    keyboard focus, Tab moves the focus as usual), S scopes, C colour-critical.
  - *Photos:* ← / → previous / next photo in the Media Pool, on the Photo page and in the Photo Album (Shift extends
    the selection; not while a slider, text box or drawer has the keys), Ctrl+A or Shift+A select all, Esc clears the
    selection, Ctrl+Shift+I import, Ctrl+Shift+E Export drawer, Ctrl+S / Ctrl+Shift+S Save / Save as, Ctrl+' make a
    version (Lightroom's virtual copy: a new photo named "… (copy)" on the same original, with this photo's edit).
  - *Editing:* Ctrl+Z, Ctrl+Y or Ctrl+Shift+Z undo / redo; Ctrl+Shift+C / Ctrl+Shift+V copy / paste the edit style
    (crop, rotation and lens corrections stay; in the Photo Album, paste goes to all the selected photos); `\` or Y
    compare with the original; R crop (R again or Enter applies, Esc cancels, X swaps the ratio); V black & white;
    Z zone map (B&W only); J clipping warning; double-click a slider's label to reset it. Masks and healing keys
    (K, M, Shift+M, Q, O, H, `[` `]`, …) are under *Masks and healing*.
  - *Octane's own:* Ctrl+K search tools and actions, Ctrl+F section search.
  - *Not Lightroom's:* L, C, Z and S keep Octane's meanings (Lightroom: lights out, compare view, zoom, soft proofing),
    and so do E (Lightroom's Loupe view), Ctrl+S (Save Metadata to File) and Ctrl+K / Ctrl+F (keywords, Library
    filter). Octane has no ratings, flags or white-balance eyedropper, so 0–5, P / X / U and W do nothing.
- **Materials:** Mica on the title bar; frosted surfaces only on floating things (search, menus, full-screen
  Inspector). **Colour-critical mode** turns all translucency off and puts the photo on a neutral mid-grey surround.
- **Look:** compact 22–24 px controls with 3 px corners and small round handles; Segoe UI Variable for the interface,
  Bahnschrift for the wordmark.

## Target system

The target is a Core Ultra 7 265KF with 64 GB of RAM. The RTX 5080 is the only render target (WebView2 is started with
`--force_high_performance_gpu`; the export renderer picks the discrete NVIDIA adapter), Windows 11 x64 only.
Numba and its CPU kernels are gone.

## AI tools (header **AI** button)

Detail enhance, AI noise reduction, AI enlarge (2x/4x), camera-shake removal, haze removal, AI sharpen and Remove area
live in Essentials > **AI tools**. The header **AI** button opens setup: it downloads the models (about 280 MB, once),
verifies them, benchmarks every DirectML GPU and the CPU, and picks the fastest. Models go to `%LOCALAPPDATA%\Octane\Models`.
*AI enlarge · faithful* is an optional extra (53 MB) with its own Install button in setup.

| Tool | Model | Runs on |
|---|---|---|
| Detail enhance, AI enlarge | Real-ESRGAN x4plus (BSD-3) | GPU via DirectML (FP16), or NVIDIA TensorRT for RTX (optional) |
| AI enlarge · faithful (optional) | 4xNomos2_hq_dat2 by Philip Hofmann (CC BY 4.0) | GPU via DirectML (FP16), or NVIDIA TensorRT for RTX (optional) |
| AI noise reduction, AI sharpen | Real-ESRGAN general x4v3 (BSD-3) | GPU via DirectML |
| Remove camera shake | NAFNet GoPro deblur (MIT) | GPU via DirectML |
| Remove haze | PGL-Net-S, RUDB weights (Apache-2.0) | GPU via DirectML |
| Remove area | LaMa big-lama (Apache-2.0) | CPU (its FFT layers are not supported by DirectML) |
| Subject mask (optional) | BiRefNet lite, onnx-community export (MIT), 224 MB | GPU via DirectML, or NVIDIA TensorRT for RTX (optional); CPU if an operator fails |
| Sky mask (optional) | Sky segmentation, U2-Net by xiongzhu666 (MIT), 176 MB | GPU via DirectML |
| Person mask (optional) | U2-Net human segmentation, rembg release (Apache-2.0), 176 MB | GPU via DirectML |

The three mask models are optional: *Download & set up everything* leaves them out, and Masks > *Subject*, *Sky* or
*Person* asks before downloading the one it needs (each also has its own *Install* in setup). Each sees the photo at
its own square input (1024 px for BiRefNet, 320 px for the U2-Nets) at the photo's Exposure.

**Subject mask speed.** DirectML runs BiRefNet node by node (`dml_fusion=False` in `ai.MODELS`). With DirectML's
default fused graph, it ran as slowly as on the CPU.
- *Measured* on an idle RTX 5080 (driver 617.42, ONNX Runtime DirectML 1.24.4) with a Core Ultra 7 265KF.
  - *Model:* the median per mask over 2048 px bases of six A7C RAWs.
  - *Mask job:* the whole `/api/ai/mask` call on one of them, including the base decode and saving the mask.
  - *First job:* the first mask of a session, which also opens the model.

  | Path | Model | Mask job | First job |
  |---|---|---|---|
  | DirectML, fused graph (before) | 3.95 s | 4.6–4.7 s | 7.7 s |
  | CPU | 3.9 s | 4.1 s | 7.9 s |
  | **DirectML, node by node (now)** | **0.16 s** | **0.62–0.65 s** | 5.0 s |

- *Same result:* the stored masks are byte-identical to before, and within 1/255 of the CPU's on every photo.
- *Not used:*
  - *Folded graph.* A graph pre-folded by ONNX Runtime and saved swung between 0.4 and 2.8 s from run to run while
    fused.
  - *FP16.* Octane's FP16 copy took 0.11 s but moved mask edges by up to 29/255 (0.2% of pixels).
- *NVIDIA TensorRT for RTX:* once installed (below), it runs BiRefNet in FP32 faster still and with far less video
  memory. Its masks are within 2/255 of the CPU's, on 0.00005% of pixels. FP16 moved edges by up to 24/255, so it is not
  used. Speed numbers stay out of this README (see *Licences* below).
- *Video memory:* DirectML pools every buffer a session has used until the session closes. BiRefNet's pool reaches
  about 10 GB, fused or not. So BiRefNet's DirectML session closes 60 s after the last AI task (`idle_release` in
  `ai.MODELS`) and when another kind of AI task starts, such as AI enlarge. On the RTX 5080 this took Octane's own video
  memory from about 10 GB to 0.4 GB.
  - *Masks within a minute of each other* keep the open session and take as long as before: 0.63–0.76 s per job,
    against 0.63–0.73 s before in the same test.
  - *A mask after the session has closed* reopens it: 4.3–4.7 s, against 5.0 s for the first mask of a session.
  - *Closing* takes about 0.25 s, at the start of the task that triggers it.
  - *Same result:* the stored masks stay byte-identical.
  - *Not used:* ONNX Runtime's arena shrinkage does not reach DirectML's pool. DirectML without the pool
    (`ep.dml.disable_memory_arena`) holds 1.2 GB between masks, but a run takes 4–10 s and peaks at 16 GB.
  - *Not affected:* the TensorRT session stays open, because it holds far less. The sky and person U2-Nets hold about
    0.6 GB each and already ran in about 13 ms on DirectML, fused or not.

Each tool stores its result as a non-destructive base layer (`ai_base.png` beside the original, shown in the layers
strip); your edits, crop and exports apply on top, and **Revert AI edits** deletes it. The AI layer is stored in
display range, so highlight detail above sensor white is clipped in it. **Limit AI results to N px long edge**
(default 3000) shrinks stored results with an antialiased Lanczos filter. AI enlarge makes the full 2x / 4x result
first (as large as the 150 MP cap allows) and then reduces the finished picture, which is crisper than enlarging
straight to the limit. AI enlarge also trims the outlines GAN upscalers draw (a dark line along a cheek, a
bright ring around an eye): each pixel is held to the range of the source pixels around it, with a soft 5-level
margin, so real detail stays. *Natural texture* restores fine texture after GAN upscaling. **Face texture** (on by
default) adds what GAN enlargement leaves out of faces: pores about 1/180 of each face's width apart on smooth skin
(not eyes, brows, lips, nostrils or hair) and fine lashes along each upper lid, snapped to the photo's lash line.
Both are sized to the face in the final picture, so a face too small to show pores gets none, and lashes need an eye
about 30 px wide. Luminance only; Natural texture sets the strength. Faces are found by YuNet (OpenCV Zoo, MIT,
0.2 MB), which installs by itself the first time.
Models are pinned to exact Hugging Face revisions (the optional faithful and person-mask models to GitHub release
assets) and checked by size and SHA-256.

**AI enlarge is pluggable.** `ai.register_enlarge_backend(name, label, run, available, note, visible)` adds a model
or engine behind the same tool (size limit, natural texture and new photo from a crop stay shared); a *Model* menu
appears in AI enlarge once more than one is shown. The models this PC's Ollama serves (127.0.0.1:11434) return text,
not images, so Ollama cannot enlarge.

**AI enlarge · faithful (optional).** Real-ESRGAN x4plus paints new detail: crisp hair strands where the photo has
only background blur, drawn-on lashes, airbrushed skin. *Faithful · 4xNomos2 DAT2* in the AI enlarge model menu keeps
the photo's own skin, hair and fabric detail and colour instead. It is a DAT transformer, several times slower than
Real-ESRGAN, so Real-ESRGAN stays the default and the menu remembers your choice.
- **Model:** [4xNomos2_hq_dat2](https://github.com/Phhofm/models/releases/tag/4xNomos2_hq_dat2) by Philip Hofmann,
  licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (the release text's "CC-BY-0.4" is a typo;
  OpenModelDB lists CC-BY-4.0). Octane downloads the author's `4xNomos2_hq_dat2_fp32.onnx` (52,855,546 bytes, SHA-256
  `f5b0b05f…5df5ca`) and converts it to FP16 on this PC; that FP16 copy is the only change made to it.
- **Setup:** AI setup lists it as *Optional*. *Download & set up everything* leaves it out; its own *Install* adds it
  and *Remove* deletes the model, its FP16 copy and its compiled TensorRT engine.
- **Scales:** 4x natively; 2x is the 4x result area-downsized per tile, as with Real-ESRGAN.
- **Exposure:** a RAW photo's base layer is stored un-exposed, 1.75 EV darker than the editor shows it, with
  highlight headroom up to sensor white. The faithful model sees each tile at the exposure you see instead. Above mid
  grey, a smooth logarithmic shoulder folds the headroom into range rather than clipping it, and the result is mapped
  back exactly.
  - *Measured* on 16 A7C portrait crops, half of them sunlit skin, white lace and bright sky: the model's PSNR rose
    0.7–1.7 dB at 2x and 1.0–1.3 dB at 4x, or 0.4–1.1 dB after *Natural texture*. Highlight levels stayed within 1% of
    before, with no visible tile seams and no measurable time on DirectML.
  - *Other models:* the Real-ESRGAN models behind enlarge, detail, noise reduction and sharpen also scored higher
    overall. Their highlights above display white came back 2–20% brighter, though, so they still get the dark base.
  - *JPEGs* are already at display exposure and go in unchanged.
  - *For developers:* a model opts in with `display_input=True` in `ai.MODELS`; the curve's start is
    `ai.DISPLAY_KNEE`.
- **Why this model:** in a side-by-side comparison on A7C portrait crops (skin, hair, lace, sequins, fur), a 2x model
  (2xPublic_realplksr_dysample_layernorm_real_nn, Apache-2.0) was much faster but smoothed skin to a plastic look,
  shifted colour and drew cartoon eyes at 4x. Real-ESRGAN invented hair strands. Nomos2 stayed closest to the
  originals. Upscalers under non-commercial licences (4x-UltraSharp, Remacri, ClearRealityV1) were not considered.

**Level lock (Real-ESRGAN x4plus).** Besides painting new detail, Real-ESRGAN x4plus shifted local tone and colour
(about 2 ΔE), brightened sunlit skin and lace, and left faint seams between its tiles in smooth areas. Detail enhance
and AI enlarge now keep the photo's own levels. After the model, each tile's input blurred by 2 px, minus the result
shrunk back to the input size and blurred alike, is added to the result. The model still draws the fine detail;
everything coarser stays the photo's.
- *Measured* on the same 16 A7C crops, at the UI defaults with *Natural texture*: PSNR rose 2.1–2.2 dB at 2x, 1.9 dB
  at 4x and 2.4–2.9 dB for detail enhance. Colour error fell from 0.9–2.7 ΔE to 0.1–1.1. Highlights above display
  white came back within 0.4% of the original's level (before: 0.6–1.4% brighter).
  - *Side effects:* the tile seams went away, fine detail was kept (high-pass correlation unchanged), and edges got
    fewer dark halos than before, not more.
  - *Noise and speed:* on noisy inputs it still gained 1.6 dB, and on DirectML it costs no time.
- *Why sRGB code values:* the same correction in linear light left dark rings around bokeh and dark bands beside
  sunlit skin. Next to a bright edge it is as large as the bright side, and the dark side cannot absorb it.
- *Blur size:* 2 px (`ai.LEVEL_SIGMA`). A smaller blur scored higher on clean crops but copied the input's colour
  noise back into noisy ones.
- *Not used* by AI noise reduction and AI sharpen: removing noise is their job, and the lock would put the coarse part
  of it back. The faithful model is unchanged.
- *For developers:* a model opts in with `level_lock=True` in `ai.MODELS`.

**FP16 on the GPU.** Real-ESRGAN x4plus runs with half-precision weights on DirectML. The FP16 copy
(`realesrgan-x4plus.<sha>.fp16v1.onnx`) is converted on this PC from the verified FP32 download the first time the
model is used. `ai.convert_fp16` edits the ONNX protobuf directly, so the `onnx` package is not needed. Inputs and
outputs stay float32, and so do Resize's roi/scales. The result is visually identical to FP32 (about 60 dB PSNR).
The faithful model is converted the same way. Its exported shape arithmetic needs two more rules: Casts to float and
float ConstantOfShape fills become float16, and integer and bool Casts are left alone. Its FP16 result is 63–72 dB
PSNR against FP32. Real-ESRGAN's FP16 file is byte-identical to before.
The next tile is inferred while the previous one is stored, so the CPU work overlaps the GPU. CPU sessions keep FP32.

**NVIDIA TensorRT for RTX (optional).** On PCs with an NVIDIA GPU, AI setup lists *GPU acceleration*. *Install*
downloads NVIDIA's ONNX Runtime plugin with the TensorRT for RTX runtime. The source is
`TensorRT-RTX-EP-ABI-v0.4.2-cu13.zip` from github.com/NVIDIA/TensorRT-RTX-EP-ABI, 105 MB, pinned by SHA-256. Only the
expected files are unpacked into `%LOCALAPPDATA%\Octane\Runtimes\tensorrt-rtx-0.4.2`.
- **Subject masks:** Masks > *Subject* uses it automatically when it is installed, unless AI setup is set to the CPU.
  If it cannot start, masks fall back to DirectML for the rest of the session.
- **What it adds:** *Real-ESRGAN x4plus · NVIDIA TensorRT* in the AI enlarge model menu, and *Faithful · 4xNomos2
  DAT2 · NVIDIA TensorRT* once the faithful model is installed. DirectML stays the default.
- **How it loads:** the plugin goes into the onnxruntime-directml build Octane already ships, so there is no CUDA
  install and no helper process. It needs an RTX 30-series or newer GPU.
- **First use:** the model is compiled for the GPU and saved as an EP-context model in `...\cache`, so later sessions
  load it quickly. This takes a few seconds for Real-ESRGAN (FP16), about a minute for BiRefNet (FP32) and a few
  minutes for the faithful model (FP16). Installing the runtime or the subject model compiles BiRefNet right away;
  otherwise the first subject mask does.
- **Fallback:** if TensorRT cannot start (driver, GPU), the job falls back to DirectML and the provider note says so.
- **Removal:** the plugin keeps its DLLs loaded until Octane exits, so removing it after use deletes the folder at the
  next start.
- **Licences:** the plugin is Apache-2.0. The TensorRT for RTX runtime is under NVIDIA's licence, which forbids
  publishing benchmark results without NVIDIA's permission, so keep speed numbers out of public docs.

## Cropping keeps the original

**Apply crop** with **Keep original** ticked (the default, in the crop bar) saves the crop as a new photo, a version
named "*name* (crop)", "(crop 2)"... placed right after the photo you cropped, which stays exactly as it was. The
version shares the RAW (a hard link, so no extra disk space; previews are its own) and carries all your edits, with
the crop and straighten as ordinary non-destructive settings: re-crop it, widen it back out or Ctrl+Z at any time.
Deleting either photo leaves the other intact. Cropping a version changes that version (Ctrl+Z undoes it); untick
Keep original to crop a photo in place. **Ctrl+'** makes the same kind of version without cropping (Lightroom's
virtual copy), named "*name* (copy)", "(copy 2)"...

**Bake crop into new photo** (Inspector → Photo → Source Cropping) is different: it bakes the crop, straighten,
perspective and lens corrections into the pixels of a new photo at full resolution, for AI tools that should work on
just that area. Colour edits carry over as settings, and the original keeps its crop box. The baked base is an
AI-style layer (`ai_base.png`), so the new photo stays editable; **Revert AI edits** on it keeps the crop.

AI tools on a cropped photo work the same way: they first make the new photo from the crop and run on that, so
AI enlarge works on just the cropped area (the size shown is the crop's), and the original is untouched.

**AI edits never change an original.** AI tools bake pixels, so on an uncropped original they first make a new photo
("*name* (AI enlarge)", "(AI denoise)"...), a version sharing the RAW, and run on that. A photo that is already a
copy (a crop version, a photo made from a crop, or an earlier AI result) takes further AI edits itself, and **Revert
AI edits** undoes them. Settings that are easy to reset (exposure, masks, brushes, healing spots) never make copies.

## Filmstrip exports

For the **35 mm JPEG sheet** and the **interactive HTML filmstrip**, the Export drawer shows a **Photos** picker: click
a thumbnail to leave it out or put it back (All / None; frames keep the library order). Or pick them in the **Media
Pool**: Shift-click a range, Ctrl-click to add or drop single photos, then **Export** (two or more selected photos
become the filmstrip) or right-click → **Filmstrip from N selected…** (opens the interactive filmstrip export) /
**Add N selected to filmstrip**. **Filmstrip style** picks the
look (Turbo, Memory page, Taped contact, Portra stack, Mono strip, Night contact, Classic, or the editable B&W collage).
The interactive page embeds the photos in colour and carries every style as CSS, so its **Theme** menu switches the
look live (colours, film-stock edge, tilt, single-column portrait layouts, black-and-white or warm tone), and **Save
selected JPEG** renders the frames in the theme on screen. The page is self-contained (no network, no RAW data).

## Export colour space

The Export drawer has a **Colour space** choice for the engine-rendered formats (16-bit PNG, compact HEIF):
**sRGB** (default, works everywhere) or **Display P3** (iPhone, iPad, Mac). For P3 the shader's view transform and
display-space steps use P3 primaries (`outputSpace` in `develop.wgsl`; same sRGB transfer curve), and the matching ICC
profile is embedded by `display_color.py`. A P3 export fails rather than going out untagged if that module is missing.
Converting a P3 export back to sRGB through its embedded profile matches the sRGB export (median 0, 95th percentile 2
levels). The live preview stays sRGB; the JPEG and filmstrip exports are sRGB. The **Instagram JPEG** is always sRGB
with the sRGB profile embedded (the Colour space choice is locked for it): Instagram ignores most colour management,
so a P3 file would look dull or shifted in the app.

**Exports tuned to how photos are seen** (Export dialog, one photo, always developed once from the RAW master):
- **JPEG · Fine (colour):** full resolution, quality 92 (inside the 85-92 range: above ~92-95 the file grows a lot with no visible gain), full 4:4:4 colour detail, sRGB.
- **JPEG · Fine (B&W):** one grey channel at quality 90: about 14% smaller than the same picture in RGB and free of faint colour tints in neutral tones. An untoned black & white photo gives its own grey; a colour photo is converted from luminance; a toned photo would lose its toning, so the dialog warns and suggests Fine (colour).
- **JPEG · 3000 px · up to 4 MB:** 3000 px on the long edge (frame included) at the highest quality up to 92 that fits in 4 MB, found by bisection.
- **Instagram JPEG · 1080 px wide:** exactly 1080 px wide (a frame counts toward it), the height from the crop's aspect: 1080 × 1080 (1:1), 1080 × 1350 (4:5), 1080 × 608 (16:9), or for Original the photo's own shape between 1080 × 566 (1.91:1) and 1080 × 1350 (4:5). Quality 92, 4:4:4, tagged sRGB. The base is developed at the size that makes the crop about 1080 px wide and then resized to exactly 1080 (`jpegInstagram` in `engine.py`); a height within 2 px of an Instagram size snaps to it, so a 16:9 crop (607.5 px) gives Instagram's 608 and a 1.91:1 crop (565.4 px) its 566.
- **Compact HEIF · up to 3 MB** (sRGB or Display P3).
- **Ultra HDR JPEG · gain map**, **HDR AVIF · PQ, 10-bit** and **HDR JPEG XL · PQ, 16-bit**, with an **HDR headroom**
  of 2, 3 (default) or 4 stops: see *HDR export* below.

Opening Export picks Fine (B&W) for an untoned black & white photo and Fine (colour) otherwise, or the Instagram JPEG when the photo's crop is held to one of the Instagram crop ratios (Photo → Source Cropping). All JPEGs are 8-bit, so smooth gradients (skies, studio backdrops, fog) could band; the engine adds faint grain (0.8 of an 8-bit level, ~0.7 px) only where the picture is smooth. Measured on a gradient: a plain 8-bit JPEG leaves a 0.3-level staircase (the output dither does not survive JPEG compression); with the grain it drops to 0.03, below visibility. The 16-bit PNG export was removed from the menu.

**Frame or no frame:** every single-photo export comes with or without the photo's own frame (Effects → Frame: white, paper or instant, 1–12% of the width), via **Add the photo's frame** in the Export dialog. The switch follows the photo (on when it has a frame) until you change it, and is off when the photo has none.

How the tagging works (`display_color.py`):
- The ICC v4 profiles are generated in code: matrix plus parametric sRGB curve, D50 PCS, Bradford `chad`. Converting
  through LittleCMS matches the maths (sRGB exactly, P3 within 1 level).
- PNG gets an `iCCP` chunk and JPEG an `APP2 ICC_PROFILE` segment.
- HEIC is tagged by setting the primaries of the encoder's `nclx` colour box (12 = Display P3). That changes one byte
  and needs no re-encode.

## Film emulation (Effects tab)

goal.md section 7's Creative tools. They sit in the Effects tab (the Creative category) and are rendered by
`develop.wgsl`, so the live preview, a 100% zoom and every export show the same thing.

- **Grain and Halation**
  - *Grain:* Film Stock presets, Amount, Size, Roughness and **Colour** (independent grain per dye layer). Grain is
    strongest in the midtones, as on a print. Its lattice is sized to the photo, so every export size, full or
    3000 px, gets the same grain. When a preview pixel is bigger than a grain (the fit-size preview), the shader averages
    up to 4 × 4 grain samples per pixel, as downsizing the full-resolution export would. The fit preview then shows the
    grain the export will have, not aliased noise.
  - *Halation:* Amount, Size (0.08–0.8% of the long edge), Threshold (+0.5 to +4.5 EV above mid grey) and Hue. Light
    above the threshold, mostly its red share, spreads into a red-orange glow around bright edges, as light reflected
    off the film base exposes the red layer.
- **Glow:** Amount, Size (0.4–4% of the long edge), Threshold (−1 to +4 EV) and Warmth. It works like a diffusion
  filter: light above the threshold blooms around itself, as a tight core plus a halo three times wider.
- **LUT and Mood**
  - **Import .cube…** adds a 3D LUT (or a 1D LUT, turned into 33³) to the library's LUT store, `<library>\luts`.
    Pick it, set the **Intensity**, or **Remove** it. A photo whose LUT was removed renders without it.
  - **Input:** *Display (sRGB / Rec.709)* LUTs, the usual creative looks, apply to the finished picture after the
    curves. A Display P3 export goes through sRGB for the lookup. *Sony S-Log3 / S-Gamut3.Cine* LUTs, film emulations
    built for Sony footage, take the scene light (Rec.2020 → S-Gamut3.Cine → S-Log3) in place of the AgX view
    transform. A LUT whose name or title says S-Log3 / S-Gamut3 starts on that input.
  - Lookups are tetrahedral, in 32-bit float, from a storage buffer, so both runners give identical results.
  - **Negative Film** (Tone Response) blends AgX into a colour negative printed on positive stock, per channel in
    AgX's inset space. The negative has gamma 0.6 and a toe 4.6 stops under mid grey; the print is an S-curve with a
    3.0 density range.
    - Mid grey stays where AgX puts it (0.2145).
    - Contrast at mid grey is 1.12, against AgX's 1.04.
    - The highlight shoulder is longer: +5 EV reaches 0.93 instead of clipping.
    - Blacks sit on the print's Dmax (0.3%).
    - Slightly different layer gammas give warmer highlights and cooler shadows.

**How halation and glow match between preview and export.** Spatial effects can't run per pixel or per export tile,
because a 2048 px tile can't see a glow that reaches across the frame.

1. Both runners build a **film map** first.
   - The preview area-averages its whole base on the GPU (`film_shrink`).
   - The export area-averages the full-resolution base with OpenCV's `INTER_AREA`, the same exact-area average.
   - Either way the small copy is 768 px on the long edge.
2. `film_scene` develops that copy to scene light and extracts the halation and glow sources.
3. Seven `film_pass` steps blur them: separable Gaussians cut at 4σ, plus a 2 × 2 downscale for the glow maps.
4. Every render samples the map at its normalised position with a cubic B-spline and adds the light before the view
   transform.
   - The map is a fixed size in photo-relative units, so the preview, a zoomed region and the export tiles read the
     same map.
   - The preview rebuilds it every frame: about 0.2 ms.

**Measured** on `DSC04086.ARW` (scratch library, 6000 × 4000): the live WebGPU preview (headless Edge, 1200 × 800
base) was compared with the full-resolution 16-bit export area-averaged to 1200 × 800.

| Case | Mean difference, 8-bit levels | Effect correlation, preview vs export |
|---|---|---|
| Baseline (no film tools) | 0.99 | — |
| Grain, size 25 | 1.00 | 0.991 |
| Fine colour grain | 1.01 | 0.969 |
| Halation | 0.99 | 0.997 |
| Glow | 0.98 | 0.998 |
| Display LUT | 0.94 | 0.993 |
| S-Log3 LUT | 0.95 | 0.998 |
| Negative Film | 0.86 | 0.997 |
| All together | 0.90 | 0.996 |

- No case adds to the baseline difference. The effect correlation compares each tool's change against the baseline,
  in the preview and in the export.
- At 100% zoom the detail region matches the export's pixels to 0.25 levels, with grain and film-light correlations
  of 0.988 and 0.993.
- A preview frame takes 1.3 ms plain and 1.5 ms with every film tool on.

## HDR export

The three HDR formats in the Export dialog render the scene-referred photo once. The develop pass returns the SDR
picture (AgX and every edit, as in the Fine JPEG) and each pixel's **HDR gain** (`hdr_gain()` in `develop.wgsl`):

- The gain depends only on the scene light: none up to 1 EV above mid grey, then a smooth rise to the full headroom
  for light at the white point plus the headroom.
- The **HDR rendition** is SDR × 2^(headroom × gain) in linear light. Mid tones and the look are the SDR picture's;
  highlights that AgX's shoulder compressed get their brightness back.
- On DSC04086 at +0.7 EV and 3 stops, 2.3% of the frame is boosted, peaking at 5.4 × SDR white.

`hdr.py` writes the files:

- **Ultra HDR JPEG** (`-hdr.jpg`, sRGB or Display P3 base):
  - The SDR base is quality 92, 4:4:4, with its ICC profile and the Fine JPEG's anti-banding grain. Every viewer
    shows it.
  - The **gain map** is a full-resolution grayscale JPEG (quality 90), appended as a second image (CIPA
    Multi-Picture Format, `MPF` APP2). Full resolution keeps halos off bright edges.
  - The gain map is described twice. The Adobe / Google XMP (`hdrgm`, with the Ultra HDR v1 `Container:Directory`)
    sets min 0, max = headroom, gamma 1, offsets 0, HDR capacity 0 to headroom. ISO 21496-1 APP2 metadata says the
    same: version only in the primary, the full metadata in the gain map.
  - HDR displays apply as much of the gain as they have headroom for.
- **HDR AVIF** (`-hdr.avif`): the HDR rendition itself.
  - BT.2020 primaries, SMPTE ST 2084 (PQ), SDR white at 203 nits (ITU-R BT.2408).
  - 10-bit 4:2:0 AV1 Main profile, still picture, libaom crf 18. That is what Windows' AV1 Video Extension and
    Chrome decode.
- **HDR JPEG XL** (`-hdr.jxl`): the HDR rendition as 16-bit BT.2020 PQ (libjxl, distance 0.8, effort 7).
- The AVIF and JPEG XL are developed in Display P3 on the way, so P3 colours survive into BT.2020. Their encoder is
  **ffmpeg** (libaom-av1, libjxl), found on PATH or at `OCTANE_FFMPEG`. The WinGet ffmpeg on this machine has both;
  no Python package was added.
- A decorative frame is SDR only (gain 0).

Verified (2026-10-19) on DSC04086.

- **Ultra HDR JPEG**
  - Pillow reads the MPF index as two images at the right offsets. Pillow itself opens Ultra HDR files as plain
    JPEG, on purpose.
  - Chromium (Edge 155) decodes the gain map from the XMP alone, from the ISO 21496-1 metadata alone, and from both.
    Drawn into a float16 canvas with 3 stops of headroom (`globalHDRHeadroom`, an experimental flag), it reproduces
    the intended HDR rendition: peak 5.148 vs 5.150 × SDR white, mean difference 0.0004 in linear light. At lower
    headrooms it scales the gain by the spec's weighting.
- **AVIF and JPEG XL**
  - `ffprobe` reports BT.2020 / PQ / full range: `yuv420p10le` for the AVIF, `rgb48le` for the JPEG XL.
  - Decoded back, both match the gain-map rendition within 1–2% (about 1,100–1,230 nits peak).
  - Windows' imaging codecs open the AVIF and the Ultra HDR JPEG. JPEG XL needs Microsoft's free *JPEG XL Image
    Extension* (Store), which isn't installed here.
- This PC's LG UltraGear runs in SDR: Windows HDR is off (8 bpc, sRGB, 456 nits). The HDR rendition was checked
  numerically, not by eye.
- **To see it:** turn on *Settings → System → Display → Use HDR*, then open the Ultra HDR JPEG in Chrome or Windows
  Photos. The highlights brighten; with HDR off you see the SDR base.

**HDR preview.** When the display reports HDR (`(dynamic-range: high)`), the editor's preview canvas becomes
`rgba16float` with extended tone mapping. `main_tex_hdr` shows highlights up to 2 stops above SDR white with the
export's gain, and overlays (clipping, gamut, masks, zones) stay SDR. On an SDR display nothing changes. It was tested
in headless Edge with a forced HDR display profile: highlights reach 3.6 × SDR white, on about the same share of the
frame as the export.

## Output Check and AI suggestions

Inspector → File → **Output Check** shows how the current edit will hold up on screens Octane can't control. iPhones,
iPads and Macs show a profile-tagged export exactly as edited. Other screens can't be corrected, but **Check this
photo** measures a 1024 px render for what they lose first:
- shadow detail below L\* 12, which phones at low brightness and cheap or glossy panels crush;
- clipped whites;
- strongly saturated skin, which uncalibrated wide-gamut monitors push orange;
- very saturated colour;
- a dark overall photo.

**AI suggestions** are optional and **Off** by default. They propose at most four global slider values (Exposure,
Contrast, Highlights, Shadows, Whites, Blacks, Vibrance, Saturation, Color Temp, Tint), each with a reason, and nothing
changes until you click Apply (undo works as usual). Sources (`advisor.py`):
- **Local AI (Ollama):** a vision model in your Ollama on this PC (it picks the largest, e.g. `gemma4:26b`), called
  through `/api/chat` with a JSON schema. Nothing leaves the PC. A cold start of the 26B model took about 3.5 minutes
  on this machine.
- **Cloud AI (Codex · OpenAI):** your own Codex CLI (`codex exec`, signed in with `codex login`), read-only and
  ephemeral, constrained by a JSON schema. It sends the 1024 px preview and the slider values to OpenAI, so it's
  marked *not recommended for private photos* and the server refuses it without an explicit opt-in. An answer took
  about 26 s.

## My Presets

Lightroom-style user presets live in Inspector → Photo → **My Presets**, right under the built-in looks.

- **Save as preset…** names the current photo's settings and lets you tick which groups the preset carries:
  - Basic tone; White balance & color; Presence; Curves.
  - Color editor & skin; Color grading & primaries; Black & white.
  - Detail & noise; Effects (vignette, grain, frame); Calibration.
  - RAW decode & camera profile; Lens corrections; Crop & transform.

  Lens corrections and Crop & transform start unticked, as in Lightroom. A setting the editor gains later that no group
  covers goes into *Other tools*, so nothing is silently dropped.
- **Applying:** each preset is a thumbnail of the photo you're editing, rendered on the GPU. Click it to apply. Only
  the saved settings change; the rest of the photo, including its crop, stays as it was. Ctrl+Z undoes it.
- **Camera profiles in presets:** a custom profile is only applied to photos from the body it was made for. Other
  photos keep their own profile.
- **Managing:** select a preset to *Update from photo* (re-save it, groups editable), *Rename* or *Delete*. Photos it
  was applied to keep their settings.
- **Storage:** presets are JSON files in `<library>\presets\` (`presets.py`), so they travel with the library.
- **One photo to another without saving:** right-click → Copy edit style / Paste edit style.

## Black & white mode

**B&W** in the top bar (or **V**) switches the editor into a black & white workspace. Every photo you open on the
Photo page becomes black & white: one undoable edit, using the photo's own mix if it had one, else the last mix you
set. Untick *Convert to black & white* to keep a photo in colour for the rest of the session. Switching the mode off
changes no photo.

In the mode:
- **Inspector:** Black & White, Toning and Zone System sit at the top of the Photo tab. Colour-only tools that do
  nothing to a grey image (Vibrance, Saturation, Color Mixer, Point Color, Skin Tone, Color Grading, Color Boost,
  Global Hue, the gamut warning) are hidden. White balance and Calibration stay, because they act like filters before
  the conversion. Media Pool thumbnails show in grey.
- **Filters:** one click sets the 8-band mix like a glass filter on the lens: Neutral, Red (dark skies), Orange,
  Yellow, Green (light foliage), Blue, Portrait (lighter skin) and Infrared (glowing foliage, near-black skies). The
  mix sliders fine-tune it.
- **Toning:** Selenium, Sepia, Gold (blue-black), Platinum / palladium, Cyanotype, Split (selenium shadows, sepia
  highlights), Warm paper and Cool paper, with a Strength slider and shadow / highlight / overall hue and amount. They
  are Color Grading settings, so presets, undo and export carry them.
- **Zone System:** Ansel Adams' zones 0–X as eleven equal steps of CIE L*, with Zone V as middle grey (18 %).
  - *Show zone map* (**Z**) posterises the viewer into the zones (a preview-only flag in `develop.wgsl`).
  - Hovering a zone on the scale lights up its pixels in the photo; a click pins it.
  - With Scopes open, the scale shows the share of the photo in each zone, the histogram becomes a luminance histogram
    banded by zone, and the cursor readout names the zone and L*.
- **Film grain:** Effects → Grain has a *Film Stock* menu (Pan F 50, Acros 100, T-Max 100, FP4 125, HP5 400, Tri-X
  400, Delta 3200) that sets amount, size and roughness by eye. It works in colour too.
- **Looks** keep the photo black & white, and their thumbnails render with its mix.

**Grayscale export:** for a black & white photo, the 16-bit PNG export can be saved as a one-channel 16-bit grayscale
PNG (*Grayscale file for black & white photos*, on by default).
- `mono.py` checks that the render is neutral, then writes one grey channel with an ICC v4 Gray profile (sRGB tone
  curve, so the greys match the colour file exactly).
- One grey channel can't pick up a colour cast in a viewer, print driver or lab, and the file is about half the size
  (39 MB instead of 75 MB at 24 MP).
- A toned photo isn't neutral, so it keeps its colour channels and the Export drawer says so.

## Upload to iCloud

**Quick Windows 11 iCloud Uploader** (`tools\icloud-uploader\`) is a small separate tool, not part of the editor. It
hands exports to **your own iCloud Photos**. Run `iCloud Upload.bat` and drop photos or folders on it or on its
window, or use its command line.

- It takes HEIC/HEIF, JPEG and PNG and warns about anything else. Compact HEIF and 16-bit PNG in Display P3 look as
  edited on iPhone, iPad and Mac.
- Your files are only read, never changed.
- It never asks for, stores or types an Apple ID, password or code, and it sends nothing itself.

There are two paths:

1. **iCloud for Windows (automatic):** the tool copies the photos into the folder that Apple's iCloud for Windows app
   uploads from, and the app uploads them with the account you signed in to.
   - iCloud for Windows 7 uses `Pictures\iCloud Photos\Uploads`. Later versions upload whatever goes into **iCloud
     Photos** itself (in Explorer's navigation pane, or Pictures → iCloud Photos).
   - The tool finds the folder, or you choose it. It then checks each file (being uploaded, in sync, or taken out of
     the folder) and logs what was sent and when.
   - Without iCloud for Windows it refuses and points you to the Microsoft Store. You install the app and sign in
     yourself.
2. **iCloud website (manual):** the tool opens icloud.com/photos in your default browser and shows the photos in
   Explorer, already selected. You sign in and drag them onto the page.

**End-to-end encryption:** by default Apple holds the keys to iCloud Photos. Turning on **Advanced Data Protection**
makes iCloud Photos end-to-end encrypted, except Shared Albums.
- Turn it on in your Apple ID settings on an iPhone, iPad or Mac: Settings → your name → iCloud → Advanced Data
  Protection ([Apple's guide](https://support.apple.com/108756)).
- With it on, iCloud for Windows needs version 14.1 or later.
- icloud.com can't open your photos until you allow web access and approve the sign-in on a trusted device.

**Why there's no direct upload:** Apple has no public API for uploading to iCloud Photos. Unofficial libraries sign
in as you with your Apple ID password and two-factor code, which Octane won't handle. So the upload is always done by
Apple's own app or website. Details and command-line options are in
[tools/icloud-uploader/README.md](tools/icloud-uploader/README.md).

## Instagram carousel

**Quick Windows 11 Instagram Carousel** (`tools\instagram-carousel\`) is another small separate tool. It turns
exports into an Instagram carousel ready to post. Run `Instagram Carousel.bat` and drop photos or folders on it or on
its window, in carousel order.

What it makes:
- Up to 20 slides in one shape, because Instagram crops every slide to the first one's shape. Instagram offers three:
  - **4:5** (1080 × 1350), the default; it fills the most screen;
  - **1:1** (1080 × 1080);
  - **16:9** (1080 × 608).
- **Fit:** *Fill* crops to the shape from the centre. *White border* or *Black border* keeps the whole photo, with an
  optional 3% or 6% margin.
- **Panorama:** one wide photo is split seamlessly across 2–20 slides.
- A live preview of the slides; Up and Down set the order.
- **Output:** numbered `01.jpg`, `02.jpg`, … as sRGB JPEGs. Display P3 HEIC/PNG exports are converted to sRGB, and
  black-and-white exports stay neutral.
  - Location, camera and other EXIF data are left out.
  - The slides go into a new folder, `Pictures\Instagram carousels\<date and time>`. Your photos are only read.

**Posting:** *Open Instagram* opens instagram.com in your browser and shows the slides in Explorer, already selected.
Sign in, click **Create** (+), then drag the slides in, starting the drag on `01.jpg`. You can reorder them in
Instagram before you post.

**Why there's no direct upload:** Instagram's publishing API only takes photos from a public web server, and it needs
a Meta developer app and a Professional account. That would mean putting your photos online first, which breaks
Octane's privacy rule. Unofficial tools log in with your Instagram password and break Instagram's terms. So the tool
never logs in or uploads; you post on Instagram yourself. Details and command-line options are in
[tools/instagram-carousel/README.md](tools/instagram-carousel/README.md).

## Dialogs

No browser pop-ups: confirmations and alerts are real Windows message boxes (`/api/ui/message`), file and folder
choosers are native, and Export, Camera import and AI setup are in-page drawers (Esc closes them).

## Files

`app.py` desktop shell · `server.py` loopback API · `engine.py` base stage · `camera_profiles.py` camera profiles and
ColorChecker solver · `gpu_engine.py` export renderer · `develop.wgsl` the colour pipeline · `camera_import.py` card
scanner · `ai.py` neural tools · `Octane.html` editor · `gpu-preview.html` WebGPU runtime · `pro-ui.html` interface
shell · `profile-ui.html` Camera Profile tool, chart grid and Output Check · `display_color.py` ICC profiles, export
tagging and output check · `advisor.py` optional AI suggestions (local Ollama or Codex) · `presets.py` user presets ·
`mono.py` grayscale export for black & white photos · `mask-ui.html` Masks tab (masks, brush, ranges, AI masks,
healing) and its tools on the viewer · `local_edits.py` mask and spot schema, GPU packing, AI mask rasters and
reframing · `heal.py` heal and clone · `film.py` .cube LUT parser and LUT store · `hdr.py` Ultra HDR JPEG writer
and HDR AVIF / JPEG XL encoding ·
`tools\check_local_edits.py` checks for both · `ai-ui.html`, `app-ui.html` panels · `tools\icloud-uploader\` the
separate iCloud Photos upload tool · `tools\instagram-carousel\` the separate Instagram carousel tool.

## Verified (2026-10-16)

On this machine with Sony A7C ARWs: camera-space decode, highlight reconstruction, GPU render and 24 MP 16-bit
export, `/api/base`, WebGPU inside the WebView2 window on the RTX 5080 (Edge 155, NVIDIA Blackwell adapter,
about 3 ms per preview frame), preview/export parity, scopes and readouts, colour editor with mask view, grading
wheels, skin uniformity, Looks thumbnails, Catalog, palette and colour-critical mode.
Camera profiles: the CIEDE2000 code matches Sharma's published test pairs. A noise-free linear synthetic camera is
recovered exactly (ΔE 0.00). Two synthetic ColorChecker DNGs tagged ILCE-7C (D65 and 2856 K, with a hue twist no
matrix can absorb) were built through the editor's grid and Measure button:
- Daylight chart: mean ΔE00 0.25 / max 0.77 (matrix only 0.91 / 2.65).
- Tungsten chart: 0.29 / 0.77, paired into a dual profile.

Applied to DSC04086.ARW (A7C), the profile changed both the WebView2 live preview and the 24 MP 16-bit export by the
same amount (mean 0.69 levels, max about 35, mostly in saturated foliage). No real ColorChecker RAW was available,
so real-chart accuracy is untested.
Lightroom tools and Resolve layout: every new control renders through both runners; preview/export parity checked
with sharpening, texture, clarity, dehaze, vignette, calibration, parametric and luma curves on (±1 level). Sharpening
changes no longer refetch the base (about 4 ms per redraw). A UI audit found no clipped text or oversized controls.
Black & white mode:
- DSC04086.ARW went through the real engine and shader with every filter and toner. Untoned B&W exported as a
  16-bit one-channel PNG with the Gray profile, with values identical to the RGB export. Sepia and colour stayed RGB.
- LittleCMS maps the Gray profile to sRGB with zero difference.
- In the WebView2 window (scratch library), driven over CDP, these all worked: auto-conversion on open, the
  per-photo opt-out, mode off and on, the zone map, hover highlight, zone histogram and readout, toner Strength, film
  stocks, and Looks and Reset keeping the photo's own mix.
AI enlarge engines (scratch library and scratch `OCTANE_HOME`, DSC04090.ARW on the RTX 5080):
- The FP16 conversion passes `onnx.checker` (full check) and matches an `onnxconverter-common` conversion within FP16
  rounding. It is about 60 dB PSNR against FP32 DirectML, with no NaNs.
- The TensorRT for RTX install was checked from the pinned archive: a wrong hash and unexpected contents are both
  refused and leave nothing behind, and only the whitelisted files are written.
- Through the HTTP API, crop → AI enlarge 2x and 4x gave the right sizes on both engines, with the engine in the job
  result and the model in the history. Cancel stops within a tile.
- A simulated TensorRT failure falls back to DirectML. Removal while loaded deletes the folder on the next start.
- In the browser UI, the GPU acceleration section and the model menu render, and the menu remembers its choice.
- The real GitHub download was used once for evaluation; the in-app Install button was not clicked.
AI enlarge · faithful (scratch library and scratch `OCTANE_HOME`, A7C portrait ARWs on the RTX 5080):
- Install went through `ai.install_models` from a file copy of the pinned asset, checking size and SHA-256. A wrong
  hash is refused and leaves nothing behind. A HEAD request confirmed the GitHub URL serves the same size.
- The FP16 conversion passes `onnx.checker` (full check), with no NaNs.
- Through the HTTP API, crop → AI enlarge 2x and 4x gave the right sizes with `nomos2`, `nomos2-tensorrt` and
  `realesrgan`, with the engine in the job result and the model in the history.
- The TensorRT engine compiles once, with its message shown, and a fresh server process reuses it.
- *Remove* deleted the model, its FP16 copy and its engine and left Real-ESRGAN's alone.
- In the browser UI:
  - Setup lists the model as Optional, and *set up missing models* leaves it out.
  - The menu lists both faithful entries.
  - With Real-ESRGAN missing, Enlarge follows the chosen model.
- The in-app Install button was not clicked against GitHub.
AI input exposure for the faithful model (scratch `OCTANE_HOME`, the 16 A7C crops, RTX 5080):
- The lookup tables match the exact curve. Base → model → base returns every 16-bit code within 1.5 codes, and
  white and black stay put.
- The shipped path matches the measured transform at 65–78 dB PSNR, on DirectML and on TensorRT (TensorRT vs DirectML
  69.7 dB). Real-ESRGAN, and Nomos2 on a JPEG's base, are bit-identical to before.
- `apply_op` turns the transform on for a RAW original and leaves a JPEG original's base as it is.
Level lock for Real-ESRGAN x4plus (scratch `OCTANE_HOME`, the 16 A7C crops, RTX 5080):
- The shipped path matches the measured lock bit for bit at 4x. At 2x, 1.6x and 1x it is within 87–96 dB PSNR (the
  clip falls at a different step), including edge tiles narrower than a full tile.
- AI noise reduction, and Real-ESRGAN with the flag off, are bit-identical to before.
- On DirectML, 2x, 4x and detail enhance of a 2000×1300 image took no longer than before.
- Halos: in 7 of the crops (sunlit skin, lace, sequins, bokeh, sky, hair), the windows near edges where each variant
  erred darkest were checked by eye in Octane's default view against the original, at 2x, 4x and in a real-use 2x of
  native pixels.
Masks and healing (scratch libraries, A7C ARWs; `tools\check_local_edits.py` repeats the first three):
- The shader's output-to-photo mapping lands within 0.001 px of where the engine's own framing takes each pixel
  from (crop, straighten, perspective, distortion; 1200 px to 6000 px), so masks stay on the content.
- `buildMasks()` (JS) and `pack_masks()` (Python) gave identical buffers in 60 random cases; malformed masks and
  spots are refused.
- Heal on a synthetic grain image keeps the source's texture (0.250 vs 0.250), matches the surroundings' brightness
  and leaves no seam; 100 spots take 0.75 s on a 24 MP base.
- With 5 masks (linear, radial, brushes with erase and Auto Mask, dodge) and heal and clone spots, under crop,
  straighten, perspective and distortion, the WebGPU preview matched the engine's render within one level, and a
  native-resolution zoomed region (over a spot and a stroke) matched the 24 MP export within one level.
- Driven in the browser (WebGPU) by mouse and by script: creating each mask type, handles, painting, erase, Auto
  Mask, the overlay, dodge, size keys, Delete, undo per stroke, the section switches, switching photos, heal and
  clone spots, moving a source and New source. *Bake crop into new photo* kept the masks' effect in place (block
  mean difference 0.23 levels against a 9.9-level effect).
- 12 masks with 108,000 brush points added about 4 ms of GPU time to a preview frame; packing them takes 5–13 ms.
Range and AI mask components (scratch library, A7C ARW; `tools\check_local_edits.py` repeats the first three):
- `buildMasks()` and `pack_masks()` gave identical buffers in 80 random cases covering all six component types and
  AI rasters (one missing); raster packing returns every 8-bit sample exactly.
- On the GPU, luminance range, colour range and AI raster components matched a NumPy model of them within 0.0001
  of coverage, alone and combined with add, intersect, subtract and invert; an AI raster lands through crop and
  straighten; a colour range keeps one hue across 1.5 EV of shade (and 0.8 of it 5 EV away) and leaves other hues out.
- With luminance, colour and AI (stored raster) masks combined with a radial gradient under crop and straighten, the
  WebGPU preview matched the engine's render within one level, and a native-resolution zoomed region matched the
  4800 × 3440 export within one level. *Bake crop into new photo* resampled the AI raster into the new frame (mean
  effect difference 0.27 levels).
- Driven in headless Edge: making colour and luminance range masks, eyedropper click, drag and Shift, the range bar
  (handles, keyboard), the Intersect menu, undo per step; *Subject* with its model missing asks before downloading
  and changes nothing when declined.
- The three mask models, installed through *Install* into a scratch `OCTANE_HOME`, passed their size and SHA-256
  checks. On A7C photos: *Subject* outlined a stop sign and a group of four; *Sky* found the sky over a tree line and
  through branches, and nothing in a photo without sky; *Person* found every person in a crowded field, background
  people included, and nothing in a street scene. Made from the Masks tab as Person, *Add* Sky, *Subtract* Subject,
  then *Update*. Sky and person take about 2 s; subject about 10 s on DirectML while other work had the GPU 68 %
  busy (6 s on the CPU; FP16 weights were no faster there).
- With a real person mask (and the ranges) under crop and straighten, preview vs render and the zoomed region vs
  the 4800 × 3440 export again stayed within one level.
Not exercised: USB camera import, drag-and-drop from Explorer, the Save dialog on export, other camera brands.
Existing edits load unchanged, but photos render differently than before (AgX tone mapping, Oklab colour tools).
