// Octane develop shader: the one colour pipeline for the live preview (WebGPU in WebView2) and for every
// render and export (wgpu-native in gpu_engine.py). Input is the server's scene-referred "base": linear
// Rec.2020 with camera matrix, lens and geometry applied, plus detail layers (fine / medium / large detail in
// log2 luminance and haze transmission). Output is display-referred sRGB (encoded, 0..1).
//
// Order: dehaze -> calibration -> white balance + exposure -> texture / clarity / midtone detail -> B&W mixer
// -> tone zones -> contrast -> Oklab colour stage (hue bands, point colour, skin, defringe, shadows tint,
// saturation / vibrance, grading) -> post-crop vignette -> halation and glow -> view transform (AgX or standard,
// negative film response, or an S-Log3 LUT) -> primaries (lift / gamma / gain, contrast / pivot, colour boost)
// -> parametric curve -> point curves -> display LUT -> grain -> overlays.
//
// Film light (halation, glow) spreads light across the frame, so it cannot be computed per pixel: film_scene develops
// a small copy of the whole photo (FILM_EDGE px on the long edge) to scene-referred light, film_pass blurs the light
// sources it extracts into the film map (binding 9), and every render (preview, zoomed region, export tile) samples
// that map at its normalised position. Both runners build the map the same way, so the glow matches.
//
// Local adjustments (masks): vector brush strokes, linear and radial gradients from the recipe, rasterised here
// per pixel in the coordinates of the uncropped, unrotated photo (Frame.g0..g4 map each output pixel back through
// crop, straighten, perspective and lens distortion), so the preview, a zoomed region and export tiles all draw
// the same mask. Luminance and colour ranges select by each pixel's own value in the unedited base, and AI subject,
// sky and person masks sample a stored raster of the unframed photo through the same mapping. Like Lightroom, each
// mask's sliders are offsets added to the global sliders, weighted by the mask, inside the same scene-referred
// stages (sharpness and noise act on the base before develop()).
//
// Parameter slots. gpu-preview.html and gpu_engine.py both parse the `// @param <recipe key> [length] [curve]
// [=default]` comments below, so this list is the only definition of the parameter layout.
const I_EXPOSURE: u32 = 0u;        // @param exposure
const I_TEMPERATURE: u32 = 1u;     // @param temperature
const I_TINT: u32 = 2u;            // @param tint
const I_CONTRAST: u32 = 3u;        // @param contrast
const I_HIGHLIGHTS: u32 = 4u;      // @param highlights
const I_SHADOWS: u32 = 5u;         // @param shadows
const I_WHITES: u32 = 6u;          // @param whites
const I_BLACKS: u32 = 7u;          // @param blacks
const I_SATURATION: u32 = 8u;      // @param saturation
const I_VIBRANCE: u32 = 9u;        // @param vibrance
const I_HUE: u32 = 10u;            // @param hue
const I_TEXTURE: u32 = 11u;        // @param texture
const I_VIEW: u32 = 12u;           // @param view
const I_WHITE_POINT: u32 = 13u;    // @param whitePoint =5
const I_BWON: u32 = 14u;           // @param bwOn
const I_CLARITY: u32 = 15u;        // @param clarity
const I_BWMIX: u32 = 16u;          // @param bwMix 8
const I_DEHAZE: u32 = 24u;         // @param dehaze
const I_MID_DETAIL: u32 = 25u;     // @param midDetail
const I_LIFT: u32 = 26u;           // @param lift
const I_GAMMA: u32 = 27u;          // @param gamma
const I_GAIN: u32 = 28u;           // @param gain =1
const I_RCONTRAST: u32 = 29u;      // @param rContrast =1
const I_RPIVOT: u32 = 30u;         // @param rPivot =0.435
const I_COLOR_BOOST: u32 = 31u;    // @param colorBoost
const I_BANDS: u32 = 32u;          // @param colorBands 24
const I_RANGE_HUE: u32 = 56u;      // @param rangeHue
const I_RANGE_WIDTH: u32 = 57u;    // @param rangeWidth =60
const I_RANGE_FALLOFF: u32 = 58u;  // @param rangeFalloff =50
const I_RANGE_SHIFT: u32 = 59u;    // @param rangeHueShift
const I_RANGE_SAT: u32 = 60u;      // @param rangeSat
const I_RANGE_LIGHT: u32 = 61u;    // @param rangeLight
const I_SKIN_HUE: u32 = 62u;       // @param skinHue =30
const I_SKIN_WIDTH: u32 = 63u;     // @param skinWidth =40
const I_SKIN_HUEU: u32 = 64u;      // @param skinHueU
const I_SKIN_SATU: u32 = 65u;      // @param skinSatU
const I_SKIN_LIGHTU: u32 = 66u;    // @param skinLightU
const I_SH_HUE: u32 = 67u;         // @param shadowHue
const I_SH_COLOR: u32 = 68u;       // @param shadowColor
const I_SH_LUM: u32 = 69u;         // @param shadowLum
const I_MID_HUE: u32 = 70u;        // @param midHue
const I_MID_COLOR: u32 = 71u;      // @param midColor
const I_MID_LUM: u32 = 72u;        // @param midLum
const I_HI_HUE: u32 = 73u;         // @param highlightHue
const I_HI_COLOR: u32 = 74u;       // @param highlightColor
const I_HI_LUM: u32 = 75u;         // @param highlightLum
const I_GL_HUE: u32 = 76u;         // @param globalHue
const I_GL_COLOR: u32 = 77u;       // @param globalColor
const I_GRADE_BALANCE: u32 = 78u;  // @param gradeBalance
const I_GRADE_BLEND: u32 = 79u;    // @param gradeBlend =50
const I_CAL_SHADOW: u32 = 80u;     // @param calShadowTint
const I_CAL_RHUE: u32 = 81u;       // @param calRedHue
const I_CAL_RSAT: u32 = 82u;       // @param calRedSat
const I_CAL_GHUE: u32 = 83u;       // @param calGreenHue
const I_CAL_GSAT: u32 = 84u;       // @param calGreenSat
const I_CAL_BHUE: u32 = 85u;       // @param calBlueHue
const I_CAL_BSAT: u32 = 86u;       // @param calBlueSat
const I_VIG_AMOUNT: u32 = 87u;     // @param vigAmount
const I_VIG_MID: u32 = 88u;        // @param vigMidpoint =50
const I_VIG_ROUND: u32 = 89u;      // @param vigRoundness
const I_VIG_FEATHER: u32 = 90u;    // @param vigFeather =50
const I_VIG_HIGHLIGHTS: u32 = 91u; // @param vigHighlights
const I_GRAIN: u32 = 92u;          // @param grainAmount
const I_GRAIN_SIZE: u32 = 93u;     // @param grainSize =25
const I_GRAIN_ROUGH: u32 = 94u;    // @param grainRough =50
const I_FRINGE_P: u32 = 95u;       // @param fringePurple
const I_FRINGE_G: u32 = 96u;       // @param fringeGreen
const I_PC_HIGHLIGHTS: u32 = 97u;  // @param pcHighlights
const I_PC_LIGHTS: u32 = 98u;      // @param pcLights
const I_PC_DARKS: u32 = 99u;       // @param pcDarks
const I_PC_SHADOWS: u32 = 100u;    // @param pcShadows
const I_PC_SPLIT1: u32 = 101u;     // @param pcSplit1 =25
const I_PC_SPLIT2: u32 = 102u;     // @param pcSplit2 =50
const I_PC_SPLIT3: u32 = 103u;     // @param pcSplit3 =75
const I_CURVE: u32 = 104u;         // @param curve 16 curve
const I_CURVE_R: u32 = 120u;       // @param curveR 16 curve
const I_CURVE_G: u32 = 136u;       // @param curveG 16 curve
const I_CURVE_B: u32 = 152u;       // @param curveB 16 curve
const I_CURVE_L: u32 = 168u;       // @param curveL 16 curve
const I_SHARP: u32 = 184u;         // @param sharpness
const I_SHARP_RADIUS: u32 = 185u;  // @param sharpRadius =1
const I_SHARP_DETAIL: u32 = 186u;  // @param sharpDetail =25
const I_SHARP_MASK: u32 = 187u;    // @param sharpMasking
const I_OUTPUT_SPACE: u32 = 188u;  // @param outputSpace
const I_GRAIN_COLOR: u32 = 189u;   // @param grainColor
const I_HAL_AMOUNT: u32 = 190u;    // @param halAmount
const I_HAL_SIZE: u32 = 191u;      // @param halSize =30
const I_HAL_THRESHOLD: u32 = 192u; // @param halThreshold =50
const I_HAL_HUE: u32 = 193u;       // @param halHue =10
const I_GLOW_AMOUNT: u32 = 194u;   // @param glowAmount
const I_GLOW_SIZE: u32 = 195u;     // @param glowSize =40
const I_GLOW_THRESHOLD: u32 = 196u; // @param glowThreshold =50
const I_GLOW_WARMTH: u32 = 197u;   // @param glowWarmth
const I_LUT_AMOUNT: u32 = 198u;    // @param lutAmount =100
const I_LUT_MODE: u32 = 199u;      // @param lutMode
const I_FILM_RESPONSE: u32 = 200u; // @param filmResponse
const I_HDR_STOPS: u32 = 201u;     // @param hdrStops
// 64 x vec4 = 256 slots; the parsers read this size from the binding declaration below.
// lutMode (set by the runners): 0 no LUT loaded, 1 display LUT (sRGB in and out, after the curves), 2 S-Log3 /
// S-Gamut3.Cine LUT (scene light in, Rec.709 display out, in place of the view transform). hdrStops (set by HDR
// exports): the gain map's headroom in stops; with FLAG_HDR, main_buf writes the gain (0..1 of it) in alpha.

// Frame flags (F.c.z).
const FLAG_GAMUT: u32 = 1u;
const FLAG_CLIP: u32 = 2u;
const FLAG_RANGE_MASK: u32 = 4u;
const FLAG_SKIN_MASK: u32 = 8u;
const FLAG_DITHER: u32 = 16u;
const FLAG_SCOPE_SCENE: u32 = 32u;
const FLAG_ZONES: u32 = 64u;  // preview only: Zone System map (B&W mode)
const FLAG_HDR: u32 = 128u;   // HDR export: main_buf writes the HDR gain (hdr_gain()) in alpha

struct Frame {
  a: vec4<f32>,  // full image width, height (px); tile offset x, y
  b: vec4<u32>,  // tile width, height; blur map width, height
  c: vec4<u32>,  // probe x, y; flags; source height
  d: vec4<u32>,  // scope sample grid width, height; source margin around the tile; source width
  e: vec4<f32>,  // scene airlight rgb; 1 when the detail layers are present
  f: vec4<f32>,  // base pixels per full-resolution pixel (sharpening radius); Zone System zone to highlight + 1 (0 = none);
                 // mask overlay: packed index of the shown mask + 1 (0 = none); overlay style (0 red tint, 1 grey mask)
  // Output pixel -> source (uncropped, unrotated photo) position, all in normalised 0..1 coordinates: crop box in the
  // straightened frame (g3), inverse straighten + perspective homography (rows g0..g2), then the lens distortion
  // remap (g4.x). g4.yz is the source's width and height over its long edge, so distances are in long-edge units.
  g0: vec4<f32>,
  g1: vec4<f32>,
  g2: vec4<f32>,
  g3: vec4<f32>,
  g4: vec4<f32>,
};

@group(0) @binding(0) var<uniform> P: array<vec4<f32>, 64>;
@group(0) @binding(1) var<uniform> F: Frame;
// Two vec4 per pixel: (r, g, b, fine detail), (medium detail, large detail, haze transmission, 0).
@group(0) @binding(2) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> blurMap: array<vec4<f32>>;
@group(0) @binding(4) var outTex: texture_storage_2d<rgba8unorm, write>;
// HDR displays (main_tex_hdr): the preview canvas is rgba16float with extended tone mapping.
@group(0) @binding(4) var outTexHdr: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var<storage, read_write> outBuf: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> probeOut: array<vec4<f32>, 8>;
@group(0) @binding(7) var<storage, read_write> scopeBins: array<atomic<u32>>;
// Masks, packed by buildMasks() (gpu-preview.html) and pack_masks() (local_edits.py); layout above masks_local().
@group(0) @binding(8) var<storage, read> maskData: array<vec4<f32>>;
// Film map (halation and glow light), built by film_scene + film_pass; layout above film_light(). [0] = 0: none.
@group(0) @binding(9) var<storage, read> filmMap: array<vec4<f32>>;
// 3D LUT: [N, 0, 0, 0], [domain min], [domain max], then N^3 entries in .cube order (red fastest); see lut_apply().
@group(0) @binding(10) var<storage, read> lutData: array<vec4<f32>>;
// One film_pass step: a: source row offset, destination row offset, destination width, height; b: source width,
// height, kind (0 blur along x, 1 blur along y, 2 2x2 downscale), blur (0 halation, 1 glow, 2 wide glow).
struct Pass {
  a: vec4<u32>,
  b: vec4<u32>,
};
@group(0) @binding(12) var<uniform> FP: Pass;

const LUM2020 = vec3<f32>(0.2627002, 0.6779981, 0.0593017);
const LUM709 = vec3<f32>(0.2126390, 0.7151687, 0.0721923);
const LOG2_GREY: f32 = -2.4739312;  // log2(0.18)
const SKIN_OKLAB_HUE: f32 = 52.9;    // Oklab hue of a typical skin tone, for vibrance protection
const PI: f32 = 3.14159265;

const M709_TO_2020 = mat3x3<f32>(vec3<f32>(0.627403954, 0.069097268, 0.016391421), vec3<f32>(0.329282997, 0.919540411, 0.088013317), vec3<f32>(0.043313049, 0.011362321, 0.895595262));
// Display P3 (D65, sRGB transfer curve) for exports to Apple displays.
const M2020_TO_P3 = mat3x3<f32>(vec3<f32>(1.343578253, -0.065297453, 0.002821787), vec3<f32>(-0.282179671, 1.075787916, -0.019598495), vec3<f32>(-0.061398582, -0.010490463, 1.016776707));
const MP3_TO_2020 = mat3x3<f32>(vec3<f32>(0.753833034, 0.045743849, -0.00121034), vec3<f32>(0.198597369, 0.94177722, 0.017601717), vec3<f32>(0.047569597, 0.012478931, 0.983608623));
const LUM_P3 = vec3<f32>(0.228974564, 0.691738522, 0.079286914);
const M2020_TO_709 = mat3x3<f32>(vec3<f32>(1.660490809, -0.124550420, -0.018150730), vec3<f32>(-0.587640989, 1.132899854, -0.100578919), vec3<f32>(-0.072849820, -0.008349433, 1.118729649));
// Oklab from linear Rec.2020 (Ottosson's matrices, re-based on Rec.2020 primaries).
const OK_M1 = mat3x3<f32>(vec3<f32>(0.616755738, 0.265133064, 0.100102653), vec3<f32>(0.360198437, 0.635839364, 0.203906507), vec3<f32>(0.023045825, 0.099027572, 0.695990839));
const OK_M1I = mat3x3<f32>(vec3<f32>(2.139907025, -0.884735968, -0.048573844), vec3<f32>(-1.246389796, 2.163231089, -0.454503065), vec3<f32>(0.106482771, -0.278495121, 1.503076909));
const OK_M2 = mat3x3<f32>(vec3<f32>(0.210454255, 1.977998495, 0.025904037), vec3<f32>(0.793617785, -2.428592205, 0.782771766), vec3<f32>(-0.004072047, 0.450593710, -0.808675766));
const OK_M2I = mat3x3<f32>(vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(0.396337792, -0.105561342, -0.089484182), vec3<f32>(0.215803758, -0.063854175, -1.291485538));
// CAT16 LMS from linear Rec.2020, for von Kries white balance.
const WB_M1 = mat3x3<f32>(vec3<f32>(0.426404179, 0.156989594, 0.011535465), vec3<f32>(0.497404436, 0.781684667, 0.059645553), vec3<f32>(0.051726929, 0.077808698, 1.013805379));
const WB_M1I = mat3x3<f32>(vec3<f32>(3.062703058, -0.615231922, 0.001347542), vec3<f32>(-1.948356680, 1.678207638, -0.076565409), vec3<f32>(-0.006732185, -0.097410308, 0.992190189));
// AgX inset/outset (Troy Sobotka's AgX, Rec.709 primaries).
const AGX_IN = mat3x3<f32>(vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051), vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336), vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104));
const AGX_OUT = mat3x3<f32>(vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438), vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241), vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116));
// Sony S-Gamut3.Cine from linear Rec.2020 (both D65), for LUTs built for S-Log3 footage.
const M2020_TO_SG3C = mat3x3<f32>(vec3<f32>(1.038144062, 0.047948922, 0.030132054), vec3<f32>(-0.095452692, 0.793861849, 0.040885793), vec3<f32>(0.057308630, 0.158189229, 0.928982153));
// Film map: long edge of the halation map (the glow maps are half that). Fixed, so preview and export build the same map.
const FILM_EDGE: u32 = 768u;

fn p(i: u32) -> f32 { return P[i >> 2u][i & 3u]; }
// Output display primaries: sRGB / Rec.709 (preview and default exports) or Display P3 (outputSpace = 1).
fn out_p3() -> bool { return p(I_OUTPUT_SPACE) > 0.5; }
fn to_out(c: vec3<f32>) -> vec3<f32> { return select(M2020_TO_709 * c, M2020_TO_P3 * c, out_p3()); }
fn from_out(c: vec3<f32>) -> vec3<f32> { return select(M709_TO_2020 * c, MP3_TO_2020 * c, out_p3()); }
fn lum_out() -> vec3<f32> { return select(LUM709, LUM_P3, out_p3()); }
fn ss(a: f32, b: f32, x: f32) -> f32 { let t = clamp((x - a) / (b - a), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }
fn gauss(x: f32, c: f32, s: f32) -> f32 { let d = (x - c) / s; return exp(-0.5 * d * d); }
fn wrap360(h: f32) -> f32 { return h - 360.0 * floor(h / 360.0); }
// Signed shortest angle from a to b, degrees.
fn angdiff(a: f32, b: f32) -> f32 { return wrap360(b - a + 180.0) - 180.0; }
fn cbrt1(x: f32) -> f32 { return sign(x) * pow(max(abs(x), 1e-30), 1.0 / 3.0); }
fn to_oklab(c: vec3<f32>) -> vec3<f32> { let l = OK_M1 * c; return OK_M2 * vec3<f32>(cbrt1(l.x), cbrt1(l.y), cbrt1(l.z)); }
fn from_oklab(lab: vec3<f32>) -> vec3<f32> { let l = OK_M2I * lab; return OK_M1I * (l * l * l); }
fn srgb_dec(x: f32) -> f32 { return select(pow((x + 0.055) / 1.055, 2.4), x / 12.92, x <= 0.04045); }
fn srgb_enc(x: f32) -> f32 { let v = clamp(x, 0.0, 1.0); return select(1.055 * pow(v, 1.0 / 2.4) - 0.055, v * 12.92, v <= 0.0031308); }
fn enc3(c: vec3<f32>) -> vec3<f32> { return vec3<f32>(srgb_enc(c.x), srgb_enc(c.y), srgb_enc(c.z)); }
fn dec3(c: vec3<f32>) -> vec3<f32> { return vec3<f32>(srgb_dec(c.x), srgb_dec(c.y), srgb_dec(c.z)); }

fn inverse3(m: mat3x3<f32>) -> mat3x3<f32> {
  let a = m[0]; let b = m[1]; let c = m[2];
  let r0 = cross(b, c); let r1 = cross(c, a); let r2 = cross(a, b);
  let det = dot(a, r0);
  return transpose(mat3x3<f32>(r0, r1, r2)) * (1.0 / det);
}

// A fully saturated display colour (encoded sRGB) of an HSV hue in degrees.
fn hsv_full(deg: f32) -> vec3<f32> {
  let h = wrap360(deg) / 60.0;
  let x = 1.0 - abs(h % 2.0 - 1.0);
  let s = u32(floor(h)) % 6u;
  var rgb = vec3<f32>(1.0, x, 0.0);
  if (s == 1u) { rgb = vec3<f32>(x, 1.0, 0.0); }
  else if (s == 2u) { rgb = vec3<f32>(0.0, 1.0, x); }
  else if (s == 3u) { rgb = vec3<f32>(0.0, x, 1.0); }
  else if (s == 4u) { rgb = vec3<f32>(x, 0.0, 1.0); }
  else if (s == 5u) { rgb = vec3<f32>(1.0, 0.0, x); }
  return rgb;
}
// Oklab ab direction of a fully saturated display hue. Hue sliders are in HSV degrees (what they show).
fn hue_dir(deg: f32) -> vec2<f32> {
  let lab = to_oklab(M709_TO_2020 * dec3(hsv_full(deg)));
  return normalize(lab.yz);
}
fn hue_angle(deg: f32) -> f32 { let d = hue_dir(deg); return wrap360(degrees(atan2(d.y, d.x))); }

// Smooth (C1) interpolation between 8 hue bands centred on the Oklab hues of red, orange, yellow, green,
// aqua, blue, purple and magenta. `stride` and `comp` pick a value out of interleaved per-band settings.
fn band_value(h: f32, base: u32, stride: u32, comp: u32) -> f32 {
  var c = array<f32, 9>(29.234, 52.776, 109.769, 142.495, 194.769, 264.052, 293.774, 328.363, 389.234);
  var x = h;
  if (x < c[0]) { x = x + 360.0; }
  var k = 7u;
  for (var i = 0u; i < 8u; i = i + 1u) {
    if (x < c[i + 1u]) { k = i; break; }
  }
  let t = ss(0.0, 1.0, (x - c[k]) / (c[k + 1u] - c[k]));
  return mix(p(base + k * stride + comp), p(base + ((k + 1u) % 8u) * stride + comp), t);
}

// Point curve: up to 8 (x, y) points (unused points have x < 0), monotone-preserving cubic (Fritsch-Carlson
// tangents). Outside the end points the curve holds the end values.
fn curve_tangent(xv: array<f32, 8>, yv: array<f32, 8>, n: u32, i: u32) -> f32 {
  var xs = xv;
  var ys = yv;
  if (i == 0u) { return (ys[1] - ys[0]) / max(xs[1] - xs[0], 1e-5); }
  if (i == n - 1u) { return (ys[n - 1u] - ys[n - 2u]) / max(xs[n - 1u] - xs[n - 2u], 1e-5); }
  let h0 = max(xs[i] - xs[i - 1u], 1e-5);
  let h1 = max(xs[i + 1u] - xs[i], 1e-5);
  let d0 = (ys[i] - ys[i - 1u]) / h0;
  let d1 = (ys[i + 1u] - ys[i]) / h1;
  if (d0 * d1 <= 0.0) { return 0.0; }
  let w1 = 2.0 * h1 + h0;
  let w2 = h1 + 2.0 * h0;
  return (w1 + w2) / (w1 / d0 + w2 / d1);
}
fn curve_n(base: u32, xin: f32) -> f32 {
  var xs: array<f32, 8>;
  var ys: array<f32, 8>;
  var n = 0u;
  for (var i = 0u; i < 8u; i = i + 1u) {
    let x = p(base + 2u * i);
    if (x < -0.5) { break; }
    xs[n] = x;
    ys[n] = p(base + 2u * i + 1u);
    n = n + 1u;
  }
  if (n == 0u) { return xin; }
  if (n == 1u) { return ys[0]; }
  if (xin <= xs[0]) { return ys[0]; }
  if (xin >= xs[n - 1u]) { return ys[n - 1u]; }
  var k = 0u;
  for (var i = 0u; i < n - 1u; i = i + 1u) { if (xin >= xs[i]) { k = i; } }
  let h = max(xs[k + 1u] - xs[k], 1e-5);
  let t = (xin - xs[k]) / h;
  let t2 = t * t;
  let t3 = t2 * t;
  return (2.0 * t3 - 3.0 * t2 + 1.0) * ys[k] + (t3 - 2.0 * t2 + t) * h * curve_tangent(xs, ys, n, k)
       + (-2.0 * t3 + 3.0 * t2) * ys[k + 1u] + (t3 - t2) * h * curve_tangent(xs, ys, n, k + 1u);
}
fn curve_is_identity(base: u32) -> bool {
  return p(base + 4u) < -0.5 && abs(p(base)) + abs(p(base + 1u)) + abs(p(base + 2u) - 1.0) + abs(p(base + 3u) - 1.0) < 1e-4;
}

// Lightroom parametric curve: four tonal regions split at three movable points.
fn region(x: f32, lo: f32, hi: f32) -> f32 {
  let c = 0.5 * (lo + hi);
  let half = 0.5 * (hi - lo) + 0.12;
  return 0.5 + 0.5 * cos(PI * clamp((x - c) / half, -1.0, 1.0));
}
fn parametric(x: f32) -> f32 {
  let s1 = p(I_PC_SPLIT1) / 100.0;
  let s2 = p(I_PC_SPLIT2) / 100.0;
  let s3 = p(I_PC_SPLIT3) / 100.0;
  let adj = p(I_PC_SHADOWS) * region(x, 0.0, s1) + p(I_PC_DARKS) * region(x, s1, s2)
          + p(I_PC_LIGHTS) * region(x, s2, s3) + p(I_PC_HIGHLIGHTS) * region(x, s3, 1.0);
  return clamp(x + adj / 100.0 * 0.22 * 4.0 * x * (1.0 - x), 0.0, 1.0);
}

// Low-resolution Oklab blur of the unedited base (local means for skin uniformity), bilinear.
fn blur_at(gpos: vec2<f32>) -> vec3<f32> {
  let bw = F.b.z;
  let bh = F.b.w;
  if (bw < 2u || bh < 2u) { return vec3<f32>(-1.0); }
  let u = clamp(gpos / F.a.xy * vec2<f32>(f32(bw), f32(bh)) - 0.5, vec2<f32>(0.0), vec2<f32>(f32(bw) - 1.001, f32(bh) - 1.001));
  let i = vec2<u32>(u);
  let f = u - floor(u);
  let r0 = i.y * bw + i.x;
  let r1 = r0 + bw;
  let top = mix(blurMap[r0].xyz, blurMap[r0 + 1u].xyz, f.x);
  let bottom = mix(blurMap[r1].xyz, blurMap[r1 + 1u].xyz, f.x);
  return mix(top, bottom, f.y);
}

fn agx_curve(x: vec3<f32>) -> vec3<f32> {
  let x2 = x * x;
  let x4 = x2 * x2;
  return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

// AgX view transform with a movable white point (EV above mid grey). The black point follows so mid grey
// keeps AgX's placement; 6.5 EV reproduces Blender's AgX exactly.
fn view_agx(lin709: vec3<f32>, white_ev: f32, punchy: bool) -> vec3<f32> {
  var v = lin709;
  let y = dot(lum_out(), v);
  let mn = min(v.x, min(v.y, v.z));
  if (mn < 0.0) {
    // Out of the display gamut: desaturate toward luminance just enough to bring every channel to >= 0.
    v = select(vec3<f32>(0.0), y + (v - y) * (y / (y - mn)), y > 0.0);
  }
  let lo = LOG2_GREY - white_ev * (10.0 / 6.5);
  let hi = LOG2_GREY + white_ev;
  v = AGX_IN * v;
  v = clamp(log2(max(v, vec3<f32>(1e-10))), vec3<f32>(lo), vec3<f32>(hi));
  v = agx_curve((v - lo) / (hi - lo));
  if (punchy) {
    v = pow(max(v, vec3<f32>(0.0)), vec3<f32>(1.35));
    let l = dot(lum_out(), v);
    v = l + 1.4 * (v - l);
  }
  v = AGX_OUT * v;
  return enc3(pow(clamp(v, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2)));
}

// Display-referred sources (JPEG): soft shoulder above 0.82, then sRGB.
fn knee(x: f32) -> f32 {
  let v = max(x, 0.0);
  if (v > 0.82) { return 0.82 + 0.18 * (1.0 - exp(-(v - 0.82) / 0.18)); }
  return v;
}
fn view_standard(lin709: vec3<f32>) -> vec3<f32> { return enc3(vec3<f32>(knee(lin709.x), knee(lin709.y), knee(lin709.z))); }

fn hash_u(x: u32) -> u32 {
  var h = x * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  return (h >> 22u) ^ h;
}
fn hash2(q: vec2<f32>) -> f32 { return f32(hash_u(u32(q.x) * 1973u + hash_u(u32(q.y) + 26699u))) / 4294967295.0; }
// Value noise on an integer lattice (global pixel-independent coordinates, so tiles and preview agree).
fn value_noise(q: vec2<f32>) -> f32 {
  let i = floor(q);
  let f = q - i;
  let u = f * f * (3.0 - 2.0 * f);
  let base = vec2<f32>(i + vec2<f32>(4096.0));
  let a = hash2(base);
  let b = hash2(base + vec2<f32>(1.0, 0.0));
  let c = hash2(base + vec2<f32>(0.0, 1.0));
  let d = hash2(base + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y) - 0.5;
}
// Grain at lattice position q: luminance grain (a second, finer octave for roughness), with gc of it replaced by
// independent grain per channel.
fn grain_at(q: vec2<f32>, rough: f32, gc: f32) -> vec3<f32> {
  let n = mix(value_noise(q), value_noise(q * 2.03 + vec2<f32>(17.0, 31.0)), rough);
  if (gc <= 0.0) { return vec3<f32>(n); }
  let c = vec3<f32>(value_noise(q + vec2<f32>(5113.0, 211.0)), value_noise(q + vec2<f32>(1291.0, 7727.0)), value_noise(q + vec2<f32>(3407.0, 4093.0)));
  return mix(vec3<f32>(n), c, gc);
}

// ---------------------------------------------------------------- film emulation
// Negative film printed on positive stock: per channel, scene log exposure E (log10, mid grey 0) -> negative density
// (gamma 0.6, a toe 4.6 stops under mid grey) -> printing light -> print density (an S-curve, 3.0 density range,
// gamma ~2.7 at mid grey) -> light off the print. Mid grey lands where AgX puts it (0.2145), contrast at mid grey is
// slightly higher (1.12 vs 1.04), highlights roll off over a longer shoulder (+5 EV reaches 0.93 instead of AgX's
// clip) and blacks sit on the print's Dmax (0.3 %). The slightly different layer gammas give a gentle crossover:
// warmer highlights, cooler shadows. Runs in AgX's inset space, like AgX, so saturated colours do not skew.
fn softplus(x: vec3<f32>) -> vec3<f32> { return max(x, vec3<f32>(0.0)) + log(vec3<f32>(1.0) + exp(-abs(x))); }
fn film_print(ev: vec3<f32>) -> vec3<f32> {
  let gn = vec3<f32>(0.612, 0.6, 0.588);
  let k = 0.25;
  let et = -4.6 * 0.30103;
  let dn = gn * k * softplus((ev * 0.30103 - et) / k);
  let dn0 = gn * k * softplus(vec3<f32>(-et / k));
  let z = 3.6 * (dn0 - dn) - 1.24903;  // ln(t / (1 - t)), t = -log10(0.2145) / 3.0: mid grey's print density
  return pow(vec3<f32>(10.0), -3.0 / (1.0 + exp(-z)));
}
fn view_film(lin: vec3<f32>, white_ev: f32) -> vec3<f32> {
  var v = lin;
  let y = dot(lum_out(), v);
  let mn = min(v.x, min(v.y, v.z));
  if (mn < 0.0) { v = select(vec3<f32>(0.0), y + (v - y) * (y / (y - mn)), y > 0.0); }
  v = AGX_IN * v;
  // The white point slider stretches the exposure scale as it does AgX's (5 EV = the curve as designed).
  let ev = clamp(log2(max(v, vec3<f32>(1e-10)) / 0.18), vec3<f32>(-16.0), vec3<f32>(16.0)) * (5.0 / white_ev);
  v = AGX_OUT * pow(film_print(ev), vec3<f32>(1.0 / 2.2));
  return enc3(pow(clamp(v, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2)));
}

// Sony S-Log3 (scene reflectance -> code value 0..1).
fn slog3(x: f32) -> f32 {
  return select((x * (171.2102946929 - 95.0) / 0.01125 + 95.0) / 1023.0, (420.0 + log2((x + 0.01) / 0.19) * 0.30103 * 261.5) / 1023.0, x >= 0.01125);
}
fn lut_at(n: u32, r: u32, g: u32, b: u32) -> vec3<f32> { return lutData[3u + r + n * (g + n * b)].xyz; }
// 3D LUT lookup, tetrahedral interpolation (smoother than trilinear on steep LUTs; what Resolve uses).
fn lut_apply(c: vec3<f32>) -> vec3<f32> {
  let n = u32(lutData[0].x);
  if (n < 2u) { return c; }
  let x = clamp((c - lutData[1].xyz) / max(lutData[2].xyz - lutData[1].xyz, vec3<f32>(1e-6)), vec3<f32>(0.0), vec3<f32>(1.0)) * f32(n - 1u);
  let i = min(vec3<u32>(floor(x)), vec3<u32>(n - 2u));
  let f = x - vec3<f32>(i);
  let c000 = lut_at(n, i.x, i.y, i.z);
  let c111 = lut_at(n, i.x + 1u, i.y + 1u, i.z + 1u);
  if (f.x > f.y) {
    if (f.y > f.z) {
      let c100 = lut_at(n, i.x + 1u, i.y, i.z); let c110 = lut_at(n, i.x + 1u, i.y + 1u, i.z);
      return c000 + f.x * (c100 - c000) + f.y * (c110 - c100) + f.z * (c111 - c110);
    }
    if (f.x > f.z) {
      let c100 = lut_at(n, i.x + 1u, i.y, i.z); let c101 = lut_at(n, i.x + 1u, i.y, i.z + 1u);
      return c000 + f.x * (c100 - c000) + f.z * (c101 - c100) + f.y * (c111 - c101);
    }
    let c001 = lut_at(n, i.x, i.y, i.z + 1u); let c101 = lut_at(n, i.x + 1u, i.y, i.z + 1u);
    return c000 + f.z * (c001 - c000) + f.x * (c101 - c001) + f.y * (c111 - c101);
  }
  if (f.z > f.y) {
    let c001 = lut_at(n, i.x, i.y, i.z + 1u); let c011 = lut_at(n, i.x, i.y + 1u, i.z + 1u);
    return c000 + f.z * (c001 - c000) + f.y * (c011 - c001) + f.x * (c111 - c011);
  }
  if (f.z > f.x) {
    let c010 = lut_at(n, i.x, i.y + 1u, i.z); let c011 = lut_at(n, i.x, i.y + 1u, i.z + 1u);
    return c000 + f.y * (c010 - c000) + f.z * (c011 - c010) + f.x * (c111 - c011);
  }
  let c010 = lut_at(n, i.x, i.y + 1u, i.z); let c110 = lut_at(n, i.x + 1u, i.y + 1u, i.z);
  return c000 + f.y * (c010 - c000) + f.x * (c110 - c010) + f.z * (c111 - c110);
}
// Display LUTs take and give encoded sRGB (Rec.709); a Display P3 export goes through sRGB for the lookup.
fn lut_display(d: vec3<f32>) -> vec3<f32> {
  if (!out_p3()) { return lut_apply(d); }
  let s = enc3(M2020_TO_709 * (MP3_TO_2020 * dec3(d)));
  return enc3(M2020_TO_P3 * (M709_TO_2020 * dec3(clamp(lut_apply(s), vec3<f32>(0.0), vec3<f32>(1.0)))));
}
// S-Log3 LUTs: scene light in S-Gamut3.Cine / S-Log3, Rec.709 display out (taken as encoded sRGB).
fn lut_slog3(scene: vec3<f32>) -> vec3<f32> {
  let sg = M2020_TO_SG3C * scene;
  let r = clamp(lut_apply(vec3<f32>(slog3(sg.x), slog3(sg.y), slog3(sg.z))), vec3<f32>(0.0), vec3<f32>(1.0));
  if (!out_p3()) { return r; }
  return enc3(M2020_TO_P3 * (M709_TO_2020 * dec3(r)));
}

// Film map rows: [0] halation map width, height, glow map width, height (0 = no map), then the halation map (light
// that reaches the red layer, blurred, in .w), the glow map (light sources blurred by sigma, rgb) and a second glow map
// three times wider, each row-major. Sampled with a cubic B-spline: smooth when a 768 px map is enlarged to 8K.
fn film_rows() -> vec4<u32> {
  let h = filmMap[0];
  let hn = u32(h.x) * u32(h.y);
  let gn = u32(h.z) * u32(h.w);
  return vec4<u32>(1u, 1u + hn, 1u + hn + gn, 1u + hn + 2u * gn);  // halation, glow, wide glow, end
}
fn bspline(t: f32) -> vec4<f32> {
  let s = 1.0 - t;
  let t2 = t * t;
  return vec4<f32>(s * s * s, 3.0 * t2 * t - 6.0 * t2 + 4.0, -3.0 * t2 * t + 3.0 * t2 + 3.0 * t + 1.0, t2 * t) / 6.0;
}
fn map_cubic(off: u32, w: u32, h: u32, uv: vec2<f32>) -> vec4<f32> {
  let q = uv * vec2<f32>(f32(w), f32(h)) - 0.5;
  let i = vec2<i32>(floor(q));
  let f = q - floor(q);
  let wx = bspline(f.x);
  let wy = bspline(f.y);
  var acc = vec4<f32>(0.0);
  for (var j = 0; j < 4; j = j + 1) {
    let row = off + u32(clamp(i.y - 1 + j, 0, i32(h) - 1)) * w;
    var line = vec4<f32>(0.0);
    for (var k = 0; k < 4; k = k + 1) { line = line + wx[k] * filmMap[row + u32(clamp(i.x - 1 + k, 0, i32(w) - 1))]; }
    acc = acc + wy[j] * line;
  }
  return acc;
}
// Sigma of the halation and glow blurs, in film map pixels (sizes are fractions of the photo's long edge).
fn hal_sigma() -> f32 { return (0.0008 + p(I_HAL_SIZE) / 100.0 * 0.0072) * f32(FILM_EDGE); }
fn glow_sigma() -> f32 { return (0.004 + p(I_GLOW_SIZE) / 100.0 * 0.036) * f32(FILM_EDGE / 2u); }
fn film_on() -> bool { return p(I_HAL_AMOUNT) > 0.0 || p(I_GLOW_AMOUNT) > 0.0; }
// Light above a threshold, with a soft knee (half the threshold wide) so highlights ease into the effect.
fn soft_excess(v: f32, t: f32) -> f32 {
  let k = 0.5 * t;
  if (v <= t - k) { return 0.0; }
  if (v >= t + k) { return v - t; }
  let e = v - t + k;
  return e * e / (4.0 * k);
}
// What a scene-referred pixel contributes: glow sources (rgb, light above the glow threshold) and halation (light
// above the halation threshold that passes the emulsion to the red-sensitive layer and reflects off the film base).
fn film_sources(c: vec3<f32>) -> vec4<f32> {
  let v = min(max(c, vec3<f32>(0.0)), vec3<f32>(256.0));
  let y = dot(LUM2020, v);
  let tg = 0.18 * exp2(mix(-1.0, 4.0, p(I_GLOW_THRESHOLD) / 100.0));
  let glow = v * (soft_excess(y, tg) / max(y, 1e-6));
  let th = 0.18 * exp2(mix(0.5, 4.5, p(I_HAL_THRESHOLD) / 100.0));
  return vec4<f32>(glow, soft_excess(dot(v, vec3<f32>(0.70, 0.27, 0.03)), th));
}
// Halation and glow light at this pixel, added to the scene before the view transform.
fn film_light(gpos: vec2<f32>) -> vec3<f32> {
  let head = filmMap[0];
  if (head.x < 1.0 || !film_on()) { return vec3<f32>(0.0); }
  let uv = gpos / F.a.xy;
  let rows = film_rows();
  var add = vec3<f32>(0.0);
  let ha = p(I_HAL_AMOUNT) / 100.0;
  if (ha > 0.0) {
    var tint = M709_TO_2020 * dec3(hsv_full(p(I_HAL_HUE)));
    tint = tint / max(tint.x, max(tint.y, tint.z));
    add = add + ha * 0.6 * max(map_cubic(rows.x, u32(head.x), u32(head.y), uv).w, 0.0) * tint;
  }
  let ga = p(I_GLOW_AMOUNT) / 100.0;
  if (ga > 0.0) {
    let gw = u32(head.z);
    let gh = u32(head.w);
    let g = 0.55 * map_cubic(rows.y, gw, gh, uv).xyz + 0.45 * map_cubic(rows.z, gw, gh, uv).xyz;
    let wm = p(I_GLOW_WARMTH) / 100.0;
    var tint = M709_TO_2020 * vec3<f32>(1.0 + 0.25 * wm, 1.0, 1.0 - 0.35 * wm);
    tint = tint / dot(LUM2020, tint);
    add = add + ga * 0.5 * max(g, vec3<f32>(0.0)) * tint;
  }
  return add;
}

// HDR exports: how far above the SDR rendition (in stops, 0..1 of hdrStops) a pixel goes. A function of the scene
// light alone: nothing changes up to 1 EV above mid grey, highlights gain progressively, and light at the white point
// plus the headroom reaches the full headroom. So HDR = SDR x 2^(hdrStops x gain): the mid tones and the look stay
// those of the SDR picture, and highlights the AgX shoulder compressed get their brightness back.
fn hdr_gain(scene: vec3<f32>) -> f32 {
  let ev = log2(max(dot(LUM2020, scene), 1e-9) / 0.18);
  let wp = select(5.0, p(I_WHITE_POINT), p(I_WHITE_POINT) > 0.5);
  return ss(1.0, wp + max(p(I_HDR_STOPS), 0.5), ev);
}

// Camera calibration: move the red, green and blue primaries in hue and saturation (white stays white).
fn calibration() -> mat3x3<f32> {
  let rh = p(I_CAL_RHUE) / 100.0; let gh = p(I_CAL_GHUE) / 100.0; let bh = p(I_CAL_BHUE) / 100.0;
  var cr = vec3<f32>(1.0, max(rh, 0.0) * 0.5, max(-rh, 0.0) * 0.5);
  var cg = vec3<f32>(max(-gh, 0.0) * 0.5, 1.0, max(gh, 0.0) * 0.5);
  var cb = vec3<f32>(max(bh, 0.0) * 0.5, max(-bh, 0.0) * 0.5, 1.0);
  cr = dot(LUM2020, cr) + (cr - dot(LUM2020, cr)) * (1.0 + p(I_CAL_RSAT) / 100.0);
  cg = dot(LUM2020, cg) + (cg - dot(LUM2020, cg)) * (1.0 + p(I_CAL_GSAT) / 100.0);
  cb = dot(LUM2020, cb) + (cb - dot(LUM2020, cb)) * (1.0 + p(I_CAL_BSAT) / 100.0);
  let m = mat3x3<f32>(cr, cg, cb);
  let d = inverse3(m) * vec3<f32>(1.0);
  return mat3x3<f32>(cr * d.x, cg * d.y, cb * d.z);
}

// ---------------------------------------------------------------- masks (local adjustments)
// maskData rows (vec4):
//   [0] mask count; flags (1: Auto Mask or a colour range needs the base's Oklab, 2: a luminance range needs the
//       luminance key); row of the first mask; 0
//   then the AI mask rasters, each once: 8-bit coverage, three samples per float (b0 + 256 b1 + 65536 b2), twelve
//     per row, row-major (raster_at())
//   per mask: [amount (0..2), invert, part count, rows in this mask], then 4 rows of its 16 sliders (exposure,
//     contrast, highlights, shadows | whites, blacks, temperature, tint | texture, clarity, dehaze, saturation |
//     sharpness, noise, colour hue, colour amount), then its parts, each [type (0 brush, 1 linear, 2 radial,
//     3 luminance range, 4 colour range, 5 AI), mode (0 add, 1 subtract, 2 intersect), invert, rows in this part]
//     followed by
//     brush:  [stroke count, 0, 0, 0], then per stroke [bounding box of its points: min x, min y, max x, max y],
//             [radius (long-edge units), feather 0..1, flow 0..1, density 0..1], [erase, auto mask, point count, 0]
//             and its points: [x, y, 0, 0] each, or with Auto Mask [x, y, Oklab L, a], [b, 0, 0, 0]
//     linear: [x0, y0, x1, y1]: full effect up to (x0, y0), none from (x1, y1)
//     radial: [centre x, y, radius x, y (long-edge units)], [cos, sin of the rotation, feather 0..1, 0]
//     luminance range: [low, high (0..1 of lum_key()), smoothness 0..1, 0]
//     colour range: [sample count, refine 0..1, smoothness 0..1, 0], then per sample [Oklab L, a, b, spread]
//     AI: [row of its raster (0 = none: selects nothing), raster width, height, 0]
// Positions are normalised source coordinates (sensor_pos()).

// Where an output pixel sits in the uncropped, unrotated source photo (normalised): the same chain the base
// stage's geometry applies (engine._geometry), inverted.
fn sensor_pos(gpos: vec2<f32>) -> vec2<f32> {
  let q = vec3<f32>(F.g3.xy + gpos / F.a.xy * F.g3.zw, 1.0);
  let h = vec3<f32>(dot(F.g0.xyz, q), dot(F.g1.xyz, q), dot(F.g2.xyz, q));
  let t = h.xy / h.z;
  let s = F.g4.x;
  if (s == 0.0) { return t; }
  let pp = t * 2.0 - 1.0;
  return 0.5 + 0.5 * pp * ((1.0 + s * dot(pp, pp) * 0.5) / (1.0 + max(s, 0.0)));
}

// Brush strokes, in order: each stroke covers the pixels within its radius of its path (feathered edge, scaled by
// flow); a stroke builds up over earlier ones until it reaches its density, an erase stroke takes coverage away down
// to 1 - density. Auto Mask keeps a stroke to colours like the ones under the brush centre when it was painted.
fn brush_cover(start: u32, strokes: u32, s: vec2<f32>, asp: vec2<f32>, aa: f32, lab: vec3<f32>) -> f32 {
  var a = 0.0;
  var i = start;
  for (var k = 0u; k < strokes; k = k + 1u) {
    let bb = maskData[i];
    let sp = maskData[i + 1u];
    let hd = maskData[i + 2u];
    let n = u32(hd.z);
    let automask = hd.y > 0.5;
    let stride = select(1u, 2u, automask);
    let r = sp.x;
    if (n > 0u && length(max(vec2<f32>(0.0), max(bb.xy - s, s - bb.zw)) * asp) < r + aa) {
      let pt = i + 3u;
      var prev = maskData[pt].xy;
      var best = length((s - prev) * asp);
      var bj = 0u;
      var bt = 0.0;
      for (var j = 1u; j < n; j = j + 1u) {
        let cur = maskData[pt + j * stride].xy;
        let ab = (cur - prev) * asp;
        let ap = (s - prev) * asp;
        let t = clamp(dot(ap, ab) / max(dot(ab, ab), 1e-14), 0.0, 1.0);
        let d = length(ap - ab * t);
        if (d < best) { best = d; bj = j - 1u; bt = t; }
        prev = cur;
      }
      if (n == 1u) { bt = 0.0; }
      var cov = (1.0 - ss(r * (1.0 - sp.y) - aa * 0.5, r + aa * 0.5, best)) * sp.z;
      if (automask && cov > 0.0) {
        let j1 = min(bj + 1u, n - 1u);
        let a0 = maskData[pt + bj * 2u];
        let a1 = maskData[pt + j1 * 2u];
        let under = mix(vec3<f32>(a0.zw, maskData[pt + bj * 2u + 1u].x), vec3<f32>(a1.zw, maskData[pt + j1 * 2u + 1u].x), bt);
        let dl = lab - under;
        cov = cov * (1.0 - ss(0.05, 0.13, length(vec3<f32>(dl.x, dl.yz * 1.5))));
      }
      if (hd.x > 0.5) { a = min(a, max(a * (1.0 - cov), 1.0 - sp.w)); }
      else { a = max(a, min(sp.w, a + cov * (1.0 - a))); }
    }
    i = i + 3u + n * stride;
  }
  return a;
}

// Linear gradient: full effect up to the start line through (x0, y0), fading to none at the end line through (x1, y1).
fn linear_cover(d: vec4<f32>, s: vec2<f32>, asp: vec2<f32>, aa: f32) -> f32 {
  let ab = (d.zw - d.xy) * asp;
  let len = length(ab);
  let dir = select(vec2<f32>(1.0, 0.0), ab / len, len > 1e-9);
  return 1.0 - ss(-aa * 0.5, len + aa * 0.5, dot((s - d.xy) * asp, dir));
}

// Radial gradient: full effect inside the inner ellipse (1 - feather), fading to none at the ellipse.
fn radial_cover(c: vec4<f32>, e: vec4<f32>, s: vec2<f32>, asp: vec2<f32>, aa: f32) -> f32 {
  let q = (s - c.xy) * asp;
  let rr = max(c.zw, vec2<f32>(1e-6));
  let d = length(vec2<f32>((q.x * e.x + q.y * e.y) / rr.x, (q.y * e.x - q.x * e.y) / rr.y));
  let px = 0.5 * aa / min(rr.x, rr.y);
  return 1.0 - ss(1.0 - e.z - px, 1.0 + px, d);
}

// Ranges compare the unedited base with its fine luminance detail taken out (a resolution-independent blur), so
// noise does not speckle them and the preview, a zoomed region and the export agree.
fn range_rgb(px0: vec4<f32>) -> vec3<f32> { return max(px0.xyz * exp2(-px0.w), vec3<f32>(0.0)); }

// Luminance range key, 0..1: the lightness (CIE L* / 100) a neutral of the pixel's luminance shows on the display
// with the photo's global Exposure and view transform, so 0..100 reads like the photo's own tones.
fn lum_key(c: vec3<f32>) -> f32 {
  let y = vec3<f32>(max(dot(LUM2020, c), 0.0) * exp2(p(I_EXPOSURE)));
  let view = u32(p(I_VIEW) + 0.5);
  let wp = select(5.0, p(I_WHITE_POINT), p(I_WHITE_POINT) > 0.5);
  let yd = max(dot(lum_out(), dec3(select(view_agx(y, wp, view == 2u), view_standard(y), view == 0u))), 0.0);
  return select(yd * 9.033, 1.16 * pow(yd, 1.0 / 3.0) - 0.16, yd > 0.008856);
}

// Luminance range: full selection from low to high, fading to none over up to 0.3 beyond them (smoothness).
fn luminance_cover(d: vec4<f32>, k: f32) -> f32 {
  let f = max(d.z * 0.3, 0.004);
  return ss(d.x - f, d.x, k) * (1.0 - ss(d.y, d.y + f, k));
}

// Colour range: how close the pixel is to the nearest eyedropper sample, in chromaticity (Oklab a, b over L: the same
// at any exposure, so light and shade of one colour match) plus a little lightness. Refine sets the tolerance (a
// sampled area adds its spread), smoothness how gradually the selection fades past it.
fn color_cover(start: u32, d: vec4<f32>, lab: vec3<f32>) -> f32 {
  let tol = 0.02 + d.y * d.y * 0.22;
  let soft = d.z * 0.9;
  let q = lab.yz / max(lab.x, 0.08);
  var v = 0.0;
  for (var i = 0u; i < u32(d.x); i = i + 1u) {
    let c = maskData[start + i];
    let dist = length(q - c.yz / max(c.x, 0.08)) + 0.25 * abs(lab.x - c.x);
    let t = tol + c.w;
    v = max(v, 1.0 - ss(t * (1.0 - soft), t * (1.0 + soft) + 1e-4, dist));
  }
  return v;
}

// One 8-bit sample k of an AI raster that starts at row `base` (0..255).
fn raster_at(base: u32, k: u32) -> f32 {
  let j = k % 12u;
  let v = u32(maskData[base + k / 12u][j / 3u]);
  return f32((v >> (8u * (j % 3u))) & 255u);
}

// AI mask: the raster (coverage of the unframed photo, pixel centres at (i + 0.5) / size) sampled bilinearly at the
// source position, edges extended.
fn raster_cover(d: vec4<f32>, s: vec2<f32>) -> f32 {
  let w = u32(d.y);
  let h = u32(d.z);
  if (d.x < 0.5 || w == 0u || h == 0u) { return 0.0; }
  let u = clamp(s * vec2<f32>(f32(w), f32(h)) - 0.5, vec2<f32>(0.0), vec2<f32>(f32(w - 1u), f32(h - 1u)));
  let i0 = vec2<u32>(floor(u));
  let i1 = min(i0 + 1u, vec2<u32>(w - 1u, h - 1u));
  let f = u - floor(u);
  let b = u32(d.x);
  let top = mix(raster_at(b, i0.y * w + i0.x), raster_at(b, i0.y * w + i1.x), f.x);
  let bottom = mix(raster_at(b, i1.y * w + i0.x), raster_at(b, i1.y * w + i1.x), f.x);
  return mix(top, bottom, f.y) / 255.0;
}

struct Local {
  t0: vec4<f32>,  // exposure, contrast, highlights, shadows
  t1: vec4<f32>,  // whites, blacks, temperature, tint
  t2: vec4<f32>,  // texture, clarity, dehaze, saturation
  t3: vec4<f32>,  // sharpness, noise, colour as an Oklab a, b offset
  sel: f32,       // the overlay mask's coverage
};

// Every mask's sliders weighted by its coverage of this pixel (times its amount), summed.
fn masks_local(gpos: vec2<f32>, px0: vec4<f32>) -> Local {
  var lc: Local;
  let head = maskData[0];
  let count = u32(head.x);
  if (count == 0u) { return lc; }
  let s = sensor_pos(gpos);
  let asp = F.g4.yz;
  let aa = F.g3.z / F.a.x * asp.x;  // one output pixel in long-edge units, for anti-aliased hard edges
  let flags = u32(head.y + 0.5);
  var lab = vec3<f32>(0.0);
  var lk = 0.0;
  // Auto Mask and colour ranges compare Oklab colours, luminance ranges the luminance key, of range_rgb().
  if ((flags & 1u) != 0u) { lab = to_oklab(range_rgb(px0)); }
  if ((flags & 2u) != 0u) { lk = lum_key(range_rgb(px0)); }
  let shown = u32(F.f.z + 0.5);
  var o = max(1u, u32(head.z + 0.5));
  for (var m = 0u; m < count; m = m + 1u) {
    let h = maskData[o];
    var mv = 0.0;
    var po = o + 5u;
    for (var k = 0u; k < u32(h.z); k = k + 1u) {
      let ph = maskData[po];
      let kind = u32(ph.x + 0.5);
      var v = 0.0;
      if (kind == 0u) { v = brush_cover(po + 2u, u32(maskData[po + 1u].x), s, asp, aa, lab); }
      else if (kind == 1u) { v = linear_cover(maskData[po + 1u], s, asp, aa); }
      else if (kind == 2u) { v = radial_cover(maskData[po + 1u], maskData[po + 2u], s, asp, aa); }
      else if (kind == 3u) { v = luminance_cover(maskData[po + 1u], lk); }
      else if (kind == 4u) { v = color_cover(po + 2u, maskData[po + 1u], lab); }
      else { v = raster_cover(maskData[po + 1u], s); }
      if (ph.z > 0.5) { v = 1.0 - v; }
      let mode = u32(ph.y + 0.5);
      if (mode == 0u) { mv = max(mv, v); } else if (mode == 1u) { mv = mv * (1.0 - v); } else { mv = mv * v; }
      po = po + u32(ph.w);
    }
    if (h.y > 0.5) { mv = 1.0 - mv; }
    if (m + 1u == shown) { lc.sel = mv; }
    let w = mv * h.x;
    if (w > 0.0) {
      lc.t0 = lc.t0 + maskData[o + 1u] * w;
      lc.t1 = lc.t1 + maskData[o + 2u] * w;
      lc.t2 = lc.t2 + maskData[o + 3u] * w;
      let a4 = maskData[o + 4u];
      var ab = lc.t3.zw;
      if (a4.w > 0.0) { ab = ab + hue_dir(a4.z) * (a4.w / 100.0 * 0.06 * w); }
      lc.t3 = vec4<f32>(lc.t3.xy + a4.xy * w, ab);
    }
    o = o + u32(h.w);
  }
  return lc;
}

struct Dev {
  scene: vec3<f32>,  // edited, scene-referred linear Rec.2020 (before the view transform)
  disp: vec3<f32>,   // display-referred sRGB, encoded
  gamut: f32,        // 1 when the edited colour is outside sRGB
  wrange: f32,       // custom colour range selection weight
  wskin: f32,        // skin range selection weight
  wmask: f32,        // coverage of the mask shown as an overlay
};

// film: add the film map's halation and glow (false while film_scene builds that map).
fn develop(px0: vec4<f32>, px1: vec4<f32>, gpos: vec2<f32>, lc: Local, film: bool) -> Dev {
  var o: Dev;
  let has_detail = F.e.w > 0.5;
  var c = px0.xyz;

  // 1. Dehaze (dark-channel transmission from the base): remove or add atmospheric haze.
  let dh = clamp((p(I_DEHAZE) + lc.t2.z) / 100.0, -1.0, 1.0);
  if (has_detail && dh != 0.0) {
    let air = F.e.xyz;
    let te = mix(1.0, clamp(px1.z, 0.05, 1.0), abs(dh));
    if (dh > 0.0) { c = max((c - air) / max(te, 0.1) + air, vec3<f32>(0.0)); }
    else { c = c * te + air * (1.0 - te); }
  }

  // 2. Camera calibration (primaries).
  if (p(I_CAL_RHUE) != 0.0 || p(I_CAL_RSAT) != 0.0 || p(I_CAL_GHUE) != 0.0 || p(I_CAL_GSAT) != 0.0 || p(I_CAL_BHUE) != 0.0 || p(I_CAL_BSAT) != 0.0) {
    c = calibration() * c;
  }

  // 3. White balance (CAT16 von Kries) and exposure; luminance-normalised so neutrals keep brightness.
  let t = (p(I_TEMPERATURE) + lc.t1.z) / 100.0;
  let tn = (p(I_TINT) + lc.t1.w) / 100.0;
  let g = vec3<f32>(exp2(t * 0.45), exp2(-tn * 0.28), exp2(-t * 0.45));
  let wpt = WB_M1I * (g * (WB_M1 * vec3<f32>(1.0)));
  c = WB_M1I * (g * (WB_M1 * c)) * (exp2(p(I_EXPOSURE) + lc.t0.x) / max(dot(LUM2020, wpt), 1e-4));
  let rgb_wb = c;

  // 4. Texture, clarity and midtone detail: base detail layers re-added in log luminance (no halos: the
  //    medium and large layers come from edge-aware filters), applied as a ratio so hue is kept.
  let tex = p(I_TEXTURE) + lc.t2.x;
  let cla = p(I_CLARITY) + lc.t2.y;
  if (has_detail && (tex != 0.0 || cla != 0.0 || p(I_MID_DETAIL) != 0.0)) {
    let ev = log2(max(dot(LUM2020, c), 1e-7) / 0.18);
    let mids = gauss(ev, 0.0, 3.2);
    let gain = tex / 100.0 * 0.9 * px0.w + cla / 100.0 * 0.8 * px1.x * mids
             + p(I_MID_DETAIL) / 100.0 * 0.6 * px1.y * mids;
    c = c * exp2(clamp(gain, -3.0, 3.0));
  }

  // 5. Black & white mixer: luminance shifted by colour, per Oklab hue band.
  if (p(I_BWON) > 0.5) {
    let lab = to_oklab(c);
    let amt = band_value(wrap360(degrees(atan2(lab.z, lab.y))), I_BWMIX, 1u, 0u) / 100.0;
    c = vec3<f32>(max(dot(LUM2020, c), 0.0) * exp2(amt * min(length(lab.yz) / 0.15, 1.0) * 2.0));
  }

  // 6. Tone zones: hue-preserving exposure per EV band around mid grey (blacks, shadows, highlights, whites).
  let zones = (vec4<f32>(p(I_BLACKS), p(I_SHADOWS), p(I_HIGHLIGHTS), p(I_WHITES)) + vec4<f32>(lc.t1.y, lc.t0.w, lc.t0.z, lc.t1.x)) / 100.0;
  if (any(zones != vec4<f32>(0.0))) {
    let ev = log2(max(dot(LUM2020, c), 1e-7) / 0.18);
    let gev = zones.x * 1.5 * gauss(ev, -5.0, 1.6) + zones.y * 1.4 * gauss(ev, -2.3, 1.5)
            + zones.z * 1.4 * gauss(ev, 1.2, 1.3) + zones.w * 1.2 * gauss(ev, 2.8, 1.1);
    c = c * exp2(gev);
  }

  // 7. Contrast: a power curve about mid grey in log space, applied as a luminance ratio (hue and chroma kept).
  let con = clamp((p(I_CONTRAST) + lc.t0.y) / 100.0, -1.0, 1.5);
  if (con != 0.0) {
    let y = dot(LUM2020, c);
    if (y > 1e-7) { c = c * (0.18 * pow(y / 0.18, 1.0 + con * 0.8) / y); }
  }

  // 8. Colour, in Oklab LCh. Selections use the hue/chroma on entry so adjustments do not cascade.
  let lab0 = to_oklab(c);
  let c0 = length(lab0.yz);
  let h0 = wrap360(degrees(atan2(lab0.z, lab0.y)));
  var L = lab0.x;
  var C = c0;
  var h = h0 + p(I_HUE);
  let wc = ss(0.004, 0.04, c0);  // neutrals stay neutral

  // Colour mixer: hue / saturation / luminance per band, smooth falloff between bands.
  h = h + band_value(h0, I_BANDS, 3u, 0u) * 0.3 * wc;
  C = C * max(0.0, 1.0 + band_value(h0, I_BANDS, 3u, 1u) / 100.0 * wc);
  L = L * (1.0 + band_value(h0, I_BANDS, 3u, 2u) / 100.0 * 0.35 * wc);

  // Point colour: custom hue range with adjustable width and falloff.
  let rhalf = max(p(I_RANGE_WIDTH), 1.0) * 0.5;
  let rsoft = rhalf * clamp(p(I_RANGE_FALLOFF) / 100.0, 0.0, 1.0);
  let wr = (1.0 - ss(rhalf - rsoft, rhalf + rsoft + 0.001, abs(angdiff(hue_angle(p(I_RANGE_HUE)), h0)))) * ss(0.004, 0.03, c0);
  o.wrange = wr;
  h = h + p(I_RANGE_SHIFT) * 0.3 * wr;
  C = C * max(0.0, 1.0 + p(I_RANGE_SAT) / 100.0 * wr);
  L = L * (1.0 + p(I_RANGE_LIGHT) / 100.0 * 0.35 * wr);

  // Skin tone uniformity: hue pulled to the range centre; saturation and lightness pulled to the local mean.
  let scentre = hue_angle(p(I_SKIN_HUE));
  let shalf = max(p(I_SKIN_WIDTH), 1.0) * 0.5;
  let ws = (1.0 - ss(shalf * 0.5, shalf * 1.5, abs(angdiff(scentre, h0)))) * ss(0.01, 0.035, c0) * (1.0 - ss(0.20, 0.30, c0));
  o.wskin = ws;
  if (ws > 0.0) {
    h = h + angdiff(h0, scentre) * p(I_SKIN_HUEU) / 100.0 * ws;
    let bl = blur_at(gpos);
    if (bl.x >= 0.0) {
      let base = to_oklab(rgb_wb);
      L = L * mix(1.0, clamp(bl.x / max(base.x, 1e-4), 0.5, 2.0), p(I_SKIN_LIGHTU) / 100.0 * ws);
      C = C * mix(1.0, clamp(length(bl.yz) / max(length(base.yz), 1e-4), 0.5, 2.0), p(I_SKIN_SATU) / 100.0 * ws);
    }
  }

  // Defringe: desaturate purple and green fringes along strong edges.
  if (has_detail && (p(I_FRINGE_P) > 0.0 || p(I_FRINGE_G) > 0.0)) {
    let edge = clamp(abs(px0.w) * 2.0, 0.0, 1.0);
    let purple = 1.0 - ss(25.0, 45.0, abs(angdiff(305.0, h0)));
    let green = 1.0 - ss(20.0, 40.0, abs(angdiff(140.0, h0)));
    C = C * (1.0 - clamp(edge * (purple * p(I_FRINGE_P) + green * p(I_FRINGE_G)) / 20.0, 0.0, 1.0));
  }

  // Saturation, and vibrance that favours muted colours and spares skin.
  let protect = 1.0 - 0.6 * (1.0 - ss(15.0, 35.0, abs(angdiff(SKIN_OKLAB_HUE, h0))));
  C = C * max(0.0, 1.0 + (p(I_SATURATION) + lc.t2.w) / 100.0);
  C = C * max(0.0, 1.0 + p(I_VIBRANCE) / 100.0 * 0.8 * (1.0 - ss(0.0, 0.18, C)) * protect);

  // 3-way grading + global, with luminance-aware zones (balance shifts them, blending widens the overlap).
  let lz = L - p(I_GRADE_BALANCE) / 100.0 * 0.15;
  let bln = clamp(p(I_GRADE_BLEND) / 100.0, 0.0, 1.0);
  let w_s = 1.0 - ss(0.18 - 0.12 * bln, 0.48 + 0.12 * bln, lz);
  let w_h = ss(0.58 - 0.12 * bln, 0.88 + 0.10 * bln, lz);
  let w_m = clamp(1.0 - w_s - w_h, 0.0, 1.0);
  var off = vec2<f32>(0.0);
  if (p(I_SH_COLOR) > 0.0) { off = off + hue_dir(p(I_SH_HUE)) * p(I_SH_COLOR) / 100.0 * w_s * 0.08; }
  if (p(I_MID_COLOR) > 0.0) { off = off + hue_dir(p(I_MID_HUE)) * p(I_MID_COLOR) / 100.0 * w_m * 0.06; }
  if (p(I_HI_COLOR) > 0.0) { off = off + hue_dir(p(I_HI_HUE)) * p(I_HI_COLOR) / 100.0 * w_h * 0.06; }
  if (p(I_GL_COLOR) > 0.0) { off = off + hue_dir(p(I_GL_HUE)) * p(I_GL_COLOR) / 100.0 * 0.04; }
  off.x = off.x + p(I_CAL_SHADOW) / 100.0 * 0.03 * w_s;  // calibration shadows tint: + magenta, - green
  off = (off + lc.t3.zw) * ss(0.0, 0.12, L);  // masks' colour tint joins the grading offset
  L = L + (p(I_SH_LUM) * w_s + p(I_MID_LUM) * w_m + p(I_HI_LUM) * w_h) / 100.0 * 0.08;

  let hr = radians(h);
  c = from_oklab(vec3<f32>(L, C * cos(hr) + off.x, C * sin(hr) + off.y));

  // 9. Post-crop vignette: midpoint, roundness, feather and highlight protection, relative to the crop.
  let vig = p(I_VIG_AMOUNT) / 100.0;
  if (vig != 0.0) {
    let rd = p(I_VIG_ROUND) / 100.0;
    let frame = (gpos - F.a.xy * 0.5) / (F.a.xy * 0.5);
    let circle = (gpos - F.a.xy * 0.5) / (min(F.a.x, F.a.y) * 0.5);
    let q = mix(frame, circle, max(rd, 0.0));
    let e = 2.0 + max(-rd, 0.0) * 6.0;
    let r = pow(pow(abs(q.x), e) + pow(abs(q.y), e), 1.0 / e);
    let start = 0.15 + p(I_VIG_MID) / 100.0 * 0.75;
    let w = ss(start, start + 0.05 + p(I_VIG_FEATHER) / 100.0 * 0.9, r);
    var k = vig * 1.6 * w;
    if (vig < 0.0) { k = k * (1.0 - p(I_VIG_HIGHLIGHTS) / 100.0 * ss(0.4, 2.0, dot(LUM2020, c))); }
    c = c * exp2(k);
  }
  // 9b. Film light: halation and glow, as light that reaches the film (before its tone response).
  if (film) { c = c + film_light(gpos); }
  o.scene = c;

  // 10. View transform to the display, blended with the negative film response; an S-Log3 LUT takes the scene light
  //     in its place (at the LUT's intensity).
  let lin = to_out(c);
  o.gamut = select(0.0, 1.0, min(lin.x, min(lin.y, lin.z)) < -0.02 * max(dot(lum_out(), lin), 0.02));
  let view = u32(p(I_VIEW) + 0.5);
  let wp = select(5.0, p(I_WHITE_POINT), p(I_WHITE_POINT) > 0.5);
  var d = select(view_agx(lin, wp, view == 2u), view_standard(lin), view == 0u);
  let fr = clamp(p(I_FILM_RESPONSE) / 100.0, 0.0, 1.0);
  if (fr > 0.0) { d = mix(d, view_film(lin, wp), fr); }
  let lut_mode = u32(p(I_LUT_MODE) + 0.5);
  let lut_k = clamp(p(I_LUT_AMOUNT) / 100.0, 0.0, 1.0);
  if (lut_mode == 2u && lut_k > 0.0) { d = mix(d, lut_slog3(c), lut_k); }

  // 11. Primaries (display-referred, like a colourist's wheels): lift / gamma / gain, contrast about a pivot,
  //     colour boost for muted colours.
  if (p(I_LIFT) != 0.0 || p(I_GAMMA) != 0.0 || p(I_GAIN) != 1.0) {
    d = max(p(I_GAIN) * (d + p(I_LIFT) * (1.0 - d)), vec3<f32>(0.0));
    d = pow(d, vec3<f32>(exp2(-p(I_GAMMA) * 2.0)));
  }
  if (p(I_RCONTRAST) != 1.0) { d = (d - p(I_RPIVOT)) * p(I_RCONTRAST) + p(I_RPIVOT); }
  if (p(I_COLOR_BOOST) != 0.0) {
    let dl = to_oklab(from_out(dec3(clamp(d, vec3<f32>(0.0), vec3<f32>(1.0)))));
    let dc = length(dl.yz);
    let k = max(0.0, 1.0 + p(I_COLOR_BOOST) / 100.0 * (1.0 - ss(0.0, 0.2, dc)));
    d = enc3(to_out(from_oklab(vec3<f32>(dl.x, dl.y * k, dl.z * k))));
  }
  d = clamp(d, vec3<f32>(0.0), vec3<f32>(1.0));

  // 12. Parametric curve, then point curves: RGB master, per channel, luma (brightness only, hue kept).
  if (p(I_PC_HIGHLIGHTS) != 0.0 || p(I_PC_LIGHTS) != 0.0 || p(I_PC_DARKS) != 0.0 || p(I_PC_SHADOWS) != 0.0) {
    d = vec3<f32>(parametric(d.x), parametric(d.y), parametric(d.z));
  }
  if (!curve_is_identity(I_CURVE)) { d = vec3<f32>(curve_n(I_CURVE, d.x), curve_n(I_CURVE, d.y), curve_n(I_CURVE, d.z)); }
  if (!curve_is_identity(I_CURVE_R)) { d.x = curve_n(I_CURVE_R, d.x); }
  if (!curve_is_identity(I_CURVE_G)) { d.y = curve_n(I_CURVE_G, d.y); }
  if (!curve_is_identity(I_CURVE_B)) { d.z = curve_n(I_CURVE_B, d.z); }
  if (!curve_is_identity(I_CURVE_L)) {
    let ye = dot(lum_out(), d);
    if (ye > 1e-5) { d = d * (curve_n(I_CURVE_L, ye) / ye); }
  }

  // 12b. Display LUT: a creative look on the finished picture, at its intensity.
  if (lut_mode == 1u && lut_k > 0.0) {
    d = mix(d, clamp(lut_display(clamp(d, vec3<f32>(0.0), vec3<f32>(1.0))), vec3<f32>(0.0), vec3<f32>(1.0)), lut_k);
  }

  // 13. Film grain: value noise on a lattice sized relative to the photo (every output size gets the same grain),
  //     strongest in the midtones, as on a print. A render whose pixels are larger than the grain (the fit-size
  //     preview) averages the grain over each pixel, as downsizing the full-resolution export does, so the preview
  //     shows the grain the export will have. Colour mixes in independent grain per dye layer.
  let ga = p(I_GRAIN) / 100.0;
  if (ga > 0.0) {
    let cell = (0.0006 + p(I_GRAIN_SIZE) / 100.0 * 0.0024) * F.a.x;
    let rough = p(I_GRAIN_ROUGH) / 100.0 * 0.6;
    let gc = clamp(p(I_GRAIN_COLOR) / 100.0, 0.0, 1.0);
    let ns = u32(clamp(ceil(2.5 / cell), 1.0, 4.0));
    var g = vec3<f32>(0.0);
    for (var j = 0u; j < ns; j = j + 1u) {
      for (var i = 0u; i < ns; i = i + 1u) {
        g = g + grain_at((gpos + (vec2<f32>(f32(i), f32(j)) + 0.5) / f32(ns) - 0.5) / cell, rough, gc);
      }
    }
    let y = dot(lum_out(), d);
    d = d + g / f32(ns * ns) * ga * 0.16 * (0.25 + 3.0 * y * (1.0 - y));
  }
  o.disp = clamp(d, vec3<f32>(0.0), vec3<f32>(1.0));
  return o;
}

// Zone System zone (0..10) of a display value: eleven equal steps of CIE L*, so Zone V is middle grey
// (18 % reflectance, L* 50), Zone 0 the deepest black and Zone X paper white.
fn zone_of(d: vec3<f32>) -> f32 {
  let y = max(dot(lum_out(), dec3(d)), 0.0);
  let lstar = select(y * 903.3, 116.0 * pow(y, 1.0 / 3.0) - 16.0, y > 0.008856);
  return clamp(floor(lstar / 10.0 + 0.5), 0.0, 10.0);
}
fn zone_grey(z: f32) -> f32 {
  let l = z * 10.0;
  return srgb_enc(select(l / 903.3, pow((l + 16.0) / 116.0, 3.0), l > 8.0));
}

// Preview overlays and output dither.
fn finish(dv: Dev, gpos: vec2<f32>) -> vec3<f32> {
  var o = dv.disp;
  let flags = F.c.z;
  let hover = F.f.y - 1.0;
  if ((flags & FLAG_ZONES) != 0u || hover >= 0.0) {
    let z = zone_of(o);
    if ((flags & FLAG_ZONES) != 0u) { o = vec3<f32>(zone_grey(z)); }
    if (hover >= 0.0 && abs(z - hover) < 0.5) { o = mix(o, vec3<f32>(0.886, 0.271, 0.235), 0.72); }
  }
  if ((flags & FLAG_RANGE_MASK) != 0u) { o = mix(vec3<f32>(dot(LUM709, o) * 0.3), o, dv.wrange); }
  if ((flags & FLAG_SKIN_MASK) != 0u) { o = mix(vec3<f32>(dot(LUM709, o) * 0.3), o, dv.wskin); }
  if (F.f.z > 0.5) {
    // Mask overlay (O): a red tint over the masked area, or the mask itself in grey.
    o = select(mix(o, vec3<f32>(0.93, 0.12, 0.10), 0.55 * dv.wmask), vec3<f32>(dv.wmask), F.f.w > 0.5);
  }
  if ((flags & FLAG_GAMUT) != 0u && dv.gamut > 0.5) { o = mix(o, vec3<f32>(0.85, 0.2, 0.95), 0.75); }
  if ((flags & FLAG_CLIP) != 0u) {
    let hi = max(o.x, max(o.y, o.z));
    if (hi >= 0.998) { o = vec3<f32>(1.0, 0.18, 0.12); } else if (hi <= 0.002) { o = vec3<f32>(0.1, 0.4, 1.0); }
  }
  if ((flags & FLAG_DITHER) != 0u) { o = o + (hash2(gpos + vec2<f32>(7919.0, 104729.0)) - 0.5) / 255.0; }
  return clamp(o, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tile_pos(id: vec2<u32>) -> vec2<f32> { return vec2<f32>(f32(id.x) + F.a.z + 0.5, f32(id.y) + F.a.w + 0.5); }

// The source holds the tile plus a margin (exports) or the whole image (preview), so sharpening can read neighbours.
fn src_index(x: i32, y: i32) -> u32 {
  return u32(clamp(y, 0, i32(F.c.w) - 1)) * F.d.w + u32(clamp(x, 0, i32(F.d.w) - 1));
}
fn lum_at(x: f32, y: f32) -> f32 {
  let x0 = floor(x);
  let y0 = floor(y);
  let fx = x - x0;
  let fy = y - y0;
  let ix = i32(x0);
  let iy = i32(y0);
  let a = dot(LUM2020, src[2u * src_index(ix, iy)].xyz);
  let b = dot(LUM2020, src[2u * src_index(ix + 1, iy)].xyz);
  let c = dot(LUM2020, src[2u * src_index(ix, iy + 1)].xyz);
  let d = dot(LUM2020, src[2u * src_index(ix + 1, iy + 1)].xyz);
  return mix(mix(a, b, fx), mix(c, d, fx), fy);
}
// Luminance unsharp mask on the base. Radius is in full-resolution pixels (scaled to the base); Detail limits
// halos; Masking keeps sharpening to edges. `amount` is the global Amount plus masks' Sharpness (negative softens);
// `nr` is masks' Noise: small deviations from the local mean are pulled in, edges are kept.
fn sharpen(rgb: vec3<f32>, sx: i32, sy: i32, amount: f32, nr: f32) -> vec3<f32> {
  if (amount == 0.0 && nr <= 0.0) { return rgb; }
  let sigma = max(0.5, p(I_SHARP_RADIUS) * F.f.x);
  let o = sigma * 1.2;
  let fx = f32(sx);
  let fy = f32(sy);
  var sum = 0.0;
  var wsum = 0.0;
  for (var j = -1; j <= 1; j = j + 1) {
    for (var i = -1; i <= 1; i = i + 1) {
      let w = exp(-0.72 * f32(i * i + j * j));
      sum = sum + w * lum_at(fx + f32(i) * o, fy + f32(j) * o);
      wsum = wsum + w;
    }
  }
  let blur = sum / wsum;
  let y = dot(LUM2020, rgb);
  var shift = 0.0;
  if (amount != 0.0) {
    let lim = (0.02 + p(I_SHARP_DETAIL) / 100.0 * 0.4) * max(blur, 1e-3);
    var d = lim * tanh((y - blur) / lim);
    if (p(I_SHARP_MASK) > 0.0) {
      let edge = (abs(lum_at(fx + o, fy) - lum_at(fx - o, fy)) + abs(lum_at(fx, fy + o) - lum_at(fx, fy - o))) / max(blur, 1e-3);
      let lo = p(I_SHARP_MASK) / 100.0 * 0.3;
      d = d * clamp((edge - lo) / (lo * 0.5 + 0.05), 0.0, 1.0);
    }
    shift = d * amount * 1.6;
  }
  if (nr > 0.0) {
    // A downscaled base has already averaged the noise away, so the smoothing fades with the base scale.
    let dn = y - blur;
    let k = 0.06 * max(blur, 1e-3);
    shift = shift - dn * nr * min(F.f.x, 1.0) * exp(-(dn * dn) / (k * k));
  }
  return rgb + shift;
}
fn develop_at(lx: u32, ly: u32, gpos: vec2<f32>) -> Dev {
  let sx = i32(lx + F.d.z);
  let sy = i32(ly + F.d.z);
  let i = src_index(sx, sy);
  let px0 = src[2u * i];
  let lc = masks_local(gpos, px0);
  let amount = clamp((p(I_SHARP) + lc.t3.x) / 100.0, -0.625, 2.0);
  var dv = develop(vec4<f32>(sharpen(px0.xyz, sx, sy, amount, clamp(lc.t3.y / 100.0, 0.0, 1.0)), px0.w), src[2u * i + 1u], gpos, lc, true);
  dv.wmask = lc.sel;
  return dv;
}

// Live preview: develop straight into the (rgba8unorm) canvas texture.
@compute @workgroup_size(16, 16)
fn main_tex(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= F.b.x || id.y >= F.b.y) { return; }
  let gpos = tile_pos(id.xy);
  let dv = develop_at(id.x, id.y, gpos);
  textureStore(outTex, vec2<i32>(id.xy), vec4<f32>(finish(dv, gpos), 1.0));
}

// Live preview on an HDR display: the SDR picture brightened by the HDR exports' gain (hdrStops = the headroom shown),
// in extended sRGB (above 1 = brighter than SDR white), so the editor shows what an HDR export holds. Overlays (clipping,
// gamut, masks, zones) stay SDR.
fn srgb_enc_ext(x: f32) -> f32 { let v = max(x, 0.0); return select(1.055 * pow(v, 1.0 / 2.4) - 0.055, v * 12.92, v <= 0.0031308); }
@compute @workgroup_size(16, 16)
fn main_tex_hdr(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= F.b.x || id.y >= F.b.y) { return; }
  let gpos = tile_pos(id.xy);
  let dv = develop_at(id.x, id.y, gpos);
  let o = finish(dv, gpos);
  let overlay = (F.c.z & (FLAG_GAMUT | FLAG_CLIP | FLAG_RANGE_MASK | FLAG_SKIN_MASK | FLAG_ZONES)) != 0u || F.f.z > 0.5 || F.f.y > 0.5;
  let k = select(exp2(p(I_HDR_STOPS) * hdr_gain(dv.scene)), 1.0, overlay || p(I_HDR_STOPS) <= 0.0);
  let l = dec3(o) * k;
  textureStore(outTexHdr, vec2<i32>(id.xy), vec4<f32>(srgb_enc_ext(l.x), srgb_enc_ext(l.y), srgb_enc_ext(l.z), 1.0));
}

// Render / export tiles: float output, quantised to 8 or 16 bit by the engine.
@compute @workgroup_size(16, 16)
fn main_buf(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= F.b.x || id.y >= F.b.y) { return; }
  let gpos = tile_pos(id.xy);
  let dv = develop_at(id.x, id.y, gpos);
  outBuf[id.y * F.b.x + id.x] = vec4<f32>(finish(dv, gpos), select(1.0, hdr_gain(dv.scene), (F.c.z & FLAG_HDR) != 0u));
}

// Film map, step 0 (preview): the whole base (src) area-averaged to the small copy (FP.a.zw), two vec4 per pixel at
// FP.a.y, the same exact-area average as OpenCV's INTER_AREA, which gpu_engine.py applies to the export's base.
@compute @workgroup_size(16, 16)
fn film_shrink(@builtin(global_invocation_id) id: vec3<u32>) {
  let w = FP.a.z;
  let h = FP.a.w;
  if (id.x >= w || id.y >= h) { return; }
  let sw = FP.b.x;
  let sh = FP.b.y;
  let fx = f32(sw) / f32(w);
  let fy = f32(sh) / f32(h);
  let x0 = f32(id.x) * fx;
  let y0 = f32(id.y) * fy;
  let x1 = min(f32(id.x + 1u) * fx, f32(sw));
  let y1 = min(f32(id.y + 1u) * fy, f32(sh));
  var a0 = vec4<f32>(0.0);
  var a1 = vec4<f32>(0.0);
  var wsum = 0.0;
  for (var y = u32(floor(y0)); f32(y) < y1 && y < sh; y = y + 1u) {
    let wy = max(min(f32(y + 1u), y1) - max(f32(y), y0), 0.0);
    for (var x = u32(floor(x0)); f32(x) < x1 && x < sw; x = x + 1u) {
      let wt = wy * max(min(f32(x + 1u), x1) - max(f32(x), x0), 0.0);
      let k = 2u * (y * sw + x);
      a0 = a0 + wt * src[k];
      a1 = a1 + wt * src[k + 1u];
      wsum = wsum + wt;
    }
  }
  let o = FP.a.y + 2u * (id.y * w + id.x);
  outBuf[o] = a0 / max(wsum, 1e-6);
  outBuf[o + 1u] = a1 / max(wsum, 1e-6);
}

// Film map, step 1: develop the small copy of the photo (bound as src, with a Frame for its size) to scene light and
// store each pixel's glow and halation sources (film_sources) at FP.a.y. Sharpening is left out: at this size it only
// adds noise to light that is about to be blurred.
@compute @workgroup_size(16, 16)
fn film_scene(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= F.b.x || id.y >= F.b.y) { return; }
  let gpos = tile_pos(id.xy);
  let i = src_index(i32(id.x + F.d.z), i32(id.y + F.d.z));
  let px0 = src[2u * i];
  let dv = develop(px0, src[2u * i + 1u], gpos, masks_local(gpos, px0), false);
  outBuf[FP.a.y + id.y * F.b.x + id.x] = film_sources(dv.scene);
}

// Film map, the other steps: a separable Gaussian blur along x or y (edges extended), or a 2x2 downscale, from rows at
// FP.a.x to rows at FP.a.y of the same buffer (gpu-preview.html filmPasses() and gpu_engine.py film_steps() list them).
@compute @workgroup_size(16, 16)
fn film_pass(@builtin(global_invocation_id) id: vec3<u32>) {
  let w = FP.a.z;
  let h = FP.a.w;
  if (id.x >= w || id.y >= h) { return; }
  let sw = FP.b.x;
  let sh = FP.b.y;
  var acc = vec4<f32>(0.0);
  if (FP.b.z == 2u) {
    for (var j = 0u; j < 2u; j = j + 1u) {
      for (var i = 0u; i < 2u; i = i + 1u) {
        acc = acc + outBuf[FP.a.x + min(id.y * 2u + j, sh - 1u) * sw + min(id.x * 2u + i, sw - 1u)];
      }
    }
    acc = acc * 0.25;
  } else {
    // The wide glow blurs the glow map again: sqrt(1 + 8) = three times the glow's sigma in all.
    let sigma = select(select(glow_sigma() * 2.8284271, glow_sigma(), FP.b.w == 1u), hal_sigma(), FP.b.w == 0u);
    let r = min(i32(ceil(4.0 * sigma)), 256);  // 4 sigma: a light 100x brighter than its surround leaves no step
    let inv = -0.5 / (sigma * sigma);
    var wsum = 0.0;
    for (var t = -r; t <= r; t = t + 1) {
      let wt = exp(inv * f32(t * t));
      var x = i32(id.x);
      var y = i32(id.y);
      if (FP.b.z == 0u) { x = clamp(x + t, 0, i32(sw) - 1); } else { y = clamp(y + t, 0, i32(sh) - 1); }
      acc = acc + wt * outBuf[FP.a.x + u32(y) * sw + u32(x)];
      wsum = wsum + wt;
    }
    acc = acc / wsum;
  }
  outBuf[FP.a.y + id.y * w + id.x] = acc;
}

// Pixel readout: scene and display values for one pixel.
@compute @workgroup_size(1)
fn probe() {
  let x = min(F.c.x, F.b.x - 1u);
  let y = min(F.c.y, F.b.y - 1u);
  let i = src_index(i32(x + F.d.z), i32(y + F.d.z));
  let dv = develop_at(x, y, tile_pos(vec2<u32>(x, y)));
  let lab = to_oklab(dv.scene);
  probeOut[0] = vec4<f32>(dv.scene, dot(LUM2020, dv.scene));
  probeOut[1] = vec4<f32>(dv.disp, dv.gamut);
  probeOut[2] = vec4<f32>(lab, wrap360(degrees(atan2(lab.z, lab.y))));
  probeOut[3] = vec4<f32>(src[2u * i].xyz, dv.wrange);
  probeOut[4] = vec4<f32>(to_oklab(src[2u * i].xyz), dv.wskin);
  // What a luminance and a colour range compare here (the mask eyedroppers).
  let rr = range_rgb(src[2u * i]);
  probeOut[5] = vec4<f32>(lum_key(rr), to_oklab(rr));
}

// Scopes on a subsampled grid: histogram (4 x 256), waveform/parade (4 channels x 256 columns x 256 levels)
// and an Oklab vectorscope (256 x 256). Display space, or scene space as -8..+4 EV around mid grey.
@compute @workgroup_size(16, 16)
fn scopes(@builtin(global_invocation_id) id: vec3<u32>) {
  let sw = F.d.x;
  let sh = F.d.y;
  if (id.x >= sw || id.y >= sh) { return; }
  let px = min(u32((f32(id.x) + 0.5) * f32(F.b.x) / f32(sw)), F.b.x - 1u);
  let py = min(u32((f32(id.y) + 0.5) * f32(F.b.y) / f32(sh)), F.b.y - 1u);
  let dv = develop_at(px, py, tile_pos(vec2<u32>(px, py)));
  var v: vec4<f32>;
  var lab: vec3<f32>;
  if ((F.c.z & FLAG_SCOPE_SCENE) != 0u) {
    let s = max(dv.scene, vec3<f32>(1e-6));
    v = vec4<f32>(clamp((log2(s / 0.18) + 8.0) / 12.0, vec3<f32>(0.0), vec3<f32>(1.0)),
                  clamp((log2(max(dot(LUM2020, dv.scene), 1e-6) / 0.18) + 8.0) / 12.0, 0.0, 1.0));
    lab = to_oklab(dv.scene);
  } else {
    v = vec4<f32>(dv.disp, dot(LUM709, dv.disp));
    lab = to_oklab(from_out(dec3(dv.disp)));
  }
  let col = min(255u, id.x * 256u / sw);
  for (var ch = 0u; ch < 4u; ch = ch + 1u) {
    let level = min(255u, u32(v[ch] * 255.0 + 0.5));
    atomicAdd(&scopeBins[ch * 256u + level], 1u);
    atomicAdd(&scopeBins[1024u + (ch * 256u + col) * 256u + level], 1u);
  }
  let vx = u32(clamp(lab.y / 0.32 * 127.5 + 128.0, 0.0, 255.0));
  let vy = u32(clamp(128.0 - lab.z / 0.32 * 127.5, 0.0, 255.0));
  atomicAdd(&scopeBins[263168u + vy * 256u + vx], 1u);
}
