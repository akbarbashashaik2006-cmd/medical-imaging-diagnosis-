// LUCENT 3D viewer.
//  • "anatomy" mode: volumetric ray-marched reconstruction of the chest from this X-ray — lung fields, pleura,
//    pulmonary vessels, airway tree, beating heart, rib cage + spine and the AI-detected disease inside the lungs.
//    Shapes / positions come from the image (src/anatomy.py); depth uses an anatomical profile (a radiograph has no depth).
//  • "3d" mode: the film as a relief surface (brightness = height) with the Grad-CAM heat-map.
//  • "2d" mode: the flat film.
import * as THREE from "three";
import { OrbitControls } from "three/addons/OrbitControls.js";

// ───────────────────────────── film relief shaders ─────────────────────────────
const FILM_VERT = /* glsl */ `
uniform sampler2D uXray;
uniform float uDepth;
uniform float uGrow;
out vec2 vUv;
out vec3 vView;
void main() {
  vUv = uv;
  float h = textureLod(uXray, uv, 2.5).r;
  vec3 p = position;
  p.z += pow(h, 1.7) * uDepth * uGrow;
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  vView = mv.xyz;
  gl_Position = projectionMatrix * mv;
}`;

const HEAT_RAMP = /* glsl */ `
vec3 heatRamp(float x) {
  x = clamp(x, 0.0, 1.0);
  vec3 a = vec3(0.05, 0.15, 0.55), b = vec3(0.0, 0.85, 0.95), c = vec3(1.0, 0.86, 0.2), d = vec3(1.0, 0.22, 0.25);
  if (x < 0.33) return mix(a, b, x / 0.33);
  if (x < 0.66) return mix(b, c, (x - 0.33) / 0.33);
  return mix(c, d, (x - 0.66) / 0.34);
}`;

const FILM_FRAG = /* glsl */ `
precision highp float;
uniform sampler2D uXray;
uniform sampler2D uHeat;
uniform float uHasHeat, uHeatAmt, uScan, uScanOn, uInvert, uTime;
in vec2 vUv;
in vec3 vView;
out vec4 fragColor;
${HEAT_RAMP}
void main() {
  float g = texture(uXray, vUv).r;
  if (uInvert > 0.5) g = 1.0 - g;
  vec3 n = normalize(cross(dFdx(vView), dFdy(vView)));
  vec3 L = normalize(vec3(-0.35, 0.55, 0.75));
  float diff = max(dot(n, L), 0.0);
  float rim = pow(1.0 - max(dot(n, normalize(-vView)), 0.0), 2.0);
  float gg = smoothstep(0.04, 0.98, g);
  vec3 film = vec3(0.74, 0.88, 1.0) * pow(gg, 1.45) * (0.42 + 0.62 * diff) + vec3(0.01, 0.025, 0.05);
  film += vec3(0.25, 0.75, 1.0) * rim * 0.12;
  float c = texture(uHeat, vUv).r * uHasHeat;
  float a = smoothstep(0.22, 0.85, c) * uHeatAmt;
  float pulse = 0.85 + 0.15 * sin(uTime * 2.2);
  vec3 col = mix(film, film * 0.35 + heatRamp(c) * 1.15 * pulse, a);
  float s = exp(-pow((vUv.y - uScan) * 55.0, 2.0)) * uScanOn;
  col += vec3(0.25, 1.0, 0.92) * s * 0.75;
  float e = smoothstep(0.0, 0.025, vUv.x) * smoothstep(0.0, 0.025, 1.0 - vUv.x) *
            smoothstep(0.0, 0.025, vUv.y) * smoothstep(0.0, 0.025, 1.0 - vUv.y);
  fragColor = vec4(col, e);
}`;

// ───────────────────────────── anatomy volume shaders ─────────────────────────────
const VOL_VERT = /* glsl */ `
out vec3 vPos;
void main() {
  vPos = position;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

const MAX_AIR = 12, MAX_BOX = 6, MAX_GV = 20;
const VOL_FRAG = /* glsl */ `
precision highp float;
precision highp sampler2D;
uniform sampler2D uDetail;   // r: x-ray (CLAHE)  g: lung vessels  b: bone ridges
uniform sampler2D uShape;    // r: lung half-thickness  g: chest half-thickness  b: heart half-thickness
uniform sampler2D uHeat;     // Grad-CAM
uniform vec3 uCam, uBoxMin, uBoxMax;
uniform float uAspect, uZ, uLungZ, uHeartZ, uMidX, uTime, uHasHeat, uClip, uStep, uGain, uScanY;
uniform float uSkin, uBones, uLungs, uVessels, uAirways, uHeart, uPath;
uniform vec4 uAirA[${MAX_AIR}];
uniform vec4 uAirB[${MAX_AIR}];
uniform int uNAir;
uniform vec4 uBoxes[${MAX_BOX}];
uniform int uNBox;
uniform vec3 uAirMin, uAirMax;
uniform float uRibTop, uRibStep, uLungTop, uLungBot;
uniform vec4 uGvA[${MAX_GV}];
uniform vec4 uGvB[${MAX_GV}];
uniform int uNGv;
uniform vec3 uGvMin, uGvMax;
in vec3 vPos;
out vec4 fragColor;

float hash3(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise3(vec3 x) {
  vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash3(i), hash3(i + vec3(1,0,0)), f.x), mix(hash3(i + vec3(0,1,0)), hash3(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(hash3(i + vec3(0,0,1)), hash3(i + vec3(1,0,1)), f.x), mix(hash3(i + vec3(0,1,1)), hash3(i + vec3(1,1,1)), f.x), f.y), f.z);
}
vec2 boxHit(vec3 ro, vec3 rd) {
  vec3 inv = 1.0 / rd;
  vec3 t0 = (uBoxMin - ro) * inv, t1 = (uBoxMax - ro) * inv;
  vec3 tn = min(t0, t1), tf = max(t0, t1);
  return vec2(max(max(tn.x, tn.y), tn.z), min(min(tf.x, tf.y), tf.z));
}
float sdSeg(vec3 p, vec3 a, vec3 b) {
  vec3 pa = p - a, ba = b - a;
  float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
  return length(pa - ba * h);
}

void main() {
  vec3 ro = uCam;
  vec3 rd = normalize(vPos - uCam);
  vec2 th = boxHit(ro, rd);
  th.x = max(th.x, 0.0);
  if (th.x >= th.y) discard;

  float jit = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  float t = th.x + uStep * jit;
  vec3 col = vec3(0.0);
  float T = 1.0;
  vec3 Lw = normalize(normalize(uCam) + vec3(-0.45, 0.7, 0.2));
  float beat = pow(max(sin(uTime * 7.2), 0.0), 10.0) + 0.55 * pow(max(sin(uTime * 7.2 - 0.9), 0.0), 10.0);
  float pulse = 0.78 + 0.22 * sin(uTime * 2.4);
  float e = 1.0 / 256.0;
  float pL = -1.0, pH = -1.0, pB = -1.0;     // previous signed "inside" values -> surface crossings
  float pFo = 1.0, pFh = 1.0, pV = 1.0;      // fissure planes, great-vessel walls
  bool pHok = false;
  float h = uStep, hNext = uStep;            // step shrinks near thin structures (ribs, vessel walls)
  float Hl = max(uLungTop - uLungBot, 0.1);

  for (int i = 0; i < 480; i++) {
    if (t > th.y || T < 0.015) break;
    vec3 p = ro + rd * t;
    h = hNext; hNext = uStep;
    t += h;
    float zn = p.z / uZ;
    if (zn > uClip) { pHok = false; pFo = 9.0; pV = 9.0; continue; }
    vec2 uv = vec2(p.x + 0.5, p.y / uAspect + 0.5);
    vec3 sh = texture(uShape, uv).rgb;
    float bodyT = sh.g;
    float az = abs(zn);
    float inside = bodyT - az;
    bool nearAir = uAirways > 0.0 && all(greaterThan(p, uAirMin)) && all(lessThan(p, uAirMax));
    if ((bodyT < 0.004 || inside < -0.08) && !nearAir) { pHok = false; pFo = 9.0; pV = 9.0; continue; }

    vec3 d3 = texture(uDetail, uv).rgb;
    float sig = 0.0;
    vec3 em = vec3(0.0);

    // chest wall: glass surface where the ray crosses the skin, faint soft tissue inside
    if (uSkin > 0.0 && (inside >= 0.0) != (pB >= 0.0) && i > 0 && bodyT > 0.09) {
      float bx = (texture(uShape, uv + vec2(e, 0.0)).g - texture(uShape, uv - vec2(e, 0.0)).g) / (2.0 * e);
      float by = (texture(uShape, uv + vec2(0.0, e)).g - texture(uShape, uv - vec2(0.0, e)).g) / (2.0 * e) / uAspect;
      vec3 n = -normalize(vec3(bx, by, -sign(zn) / uZ));
      float fres = pow(1.0 - abs(dot(n, rd)), 2.0);
      float a = uSkin * (0.012 + 0.13 * fres) * (inside >= 0.0 ? 1.0 : 0.5);
      col += T * a * vec3(0.3, 0.7, 1.0);
      T *= 1.0 - a;
    }
    pB = inside;
    float soft = smoothstep(0.0, 0.12, inside) * 0.1 * uSkin;
    sig += soft;
    em += soft * vec3(0.10, 0.18, 0.30) * (0.4 + 0.6 * d3.r);

    // skeleton: 12 pairs of ribs with costal cartilages, thoracic vertebrae, sternum and clavicles, wrapped on this
    // patient's chest wall; rib spacing and phase are fitted to the ribs visible on the film (anatomy.py: _fit_ribs)
    if (uBones > 0.0 && inside > -0.03) {
      float Zm = max(texture(uShape, vec2(uMidX + 0.5, uv.y)).g, 0.06);     // chest half-depth on this row
      float bz = zn / Zm;
      float rb = clamp(bodyT / Zm, 0.0, 1.0);
      float lat = sqrt(max(1.0 - rb * rb, 0.0));
      float rho = sqrt(lat * lat + bz * bz);                                 // 1 on the skin, 0 on the chest axis
      float s = atan(bz, lat + 1e-4) / 3.14159265 + 0.5;                     // 0 spine ... 0.5 flank ... 1 sternum
      float side = sign(p.x - uMidX);
      vec3 radial = normalize(vec3(side * lat * 0.74, 0.0, bz) + vec3(0.0, 0.0, 1e-4));
      float S = uRibStep;
      float vx = p.x - uMidX;
      float bone = 0.0, cart = 0.0;
      vec3 nb = radial;
      float rs = Zm * uZ * max(rho, 0.3) / max(sqrt(0.5476 * lat * lat + bz * bz), 0.2);   // object units per unit rho
      float near = 1.1 * uStep;                    // march finely within one coarse step of any bone
      float fine = clamp(0.35 * uStep, 0.0025, 0.006);

      if (rho > 0.7) {
        // ribs: rise slightly from the spine, sweep round the flank and fall ~3 levels to the front
        float drop = S * (2.9 * smoothstep(0.3, 1.0, s) - 0.25 * smoothstep(0.0, 0.22, s) * (1.0 - smoothstep(0.3, 0.55, s)));
        float q = (uRibTop - p.y - drop) / S;
        float k = floor(q + 0.5);
        float dy = (q - k) * S;
        float sEnd = k < 9.5 ? 1.0 : (k < 10.5 ? 0.6 : 0.5);                 // ribs 11-12 float
        float alive = step(-0.5, k) * step(k, 11.5) * smoothstep(0.03, 0.09, s) * (1.0 - smoothstep(sEnd - 0.05, sEnd, s));
        float hh = S * mix(0.15, 0.21, smoothstep(0.5, 0.95, s)) * (k < 0.5 ? 1.25 : 1.0);
        vec2 rq = vec2(dy / hh, (rho - 0.9) / 0.034);
        float rl = length(rq);
        float rib = (1.0 - smoothstep(0.6, 1.05, rl)) * alive;
        if (alive > 0.0 && length(vec2(dy, (rho - 0.9) * rs)) < 0.014 + near) hNext = fine;
        float c0 = mix(0.92, 0.78, clamp(k / 9.0, 0.0, 1.0));                // costal cartilage: short above, long below
        cart = k < 9.5 ? smoothstep(c0, c0 + 0.06, s) : 0.0;
        bone = rib;
        nb = radial * rq.y - vec3(0.0, 1.0, 0.0) * rq.x;

        // sternum: manubrium, body, xiphoid on the anterior midline
        float stTop = uRibTop - 1.7 * S, stBot = uRibTop - 8.6 * S;
        float sy = clamp((stTop - p.y) / (stTop - stBot), 0.0, 1.0);
        float sw = mix(0.05, 0.03, smoothstep(0.0, 0.25, sy)) * (1.0 - 0.55 * smoothstep(0.86, 1.0, sy));
        float sl = length(vec2(vx / sw, (rho - 0.9) / 0.03));
        float stern = (1.0 - smoothstep(0.6, 1.05, sl)) * step(stBot, p.y) * step(p.y, stTop) * step(0.0, bz);
        if (bz > 0.0 && p.y < stTop + near && p.y > stBot - near && length(vec2(vx, (rho - 0.9) * rs)) < sw + 0.01 + near) hNext = fine;
        if (stern > bone) { bone = stern; cart = 0.0; nb = radial * ((rho - 0.9) / 0.03) + vec3(vx / sw, 0.0, 0.0); }

        // clavicles: from the manubrium, along the front of the upper chest, rising to the shoulders
        float cly = uRibTop - 2.4 * S + 2.1 * S * (1.0 - smoothstep(0.5, 0.97, s));
        vec2 cq = vec2((p.y - cly) / (0.26 * S), (rho - 0.94) / 0.036);
        float cl = length(cq);
        float clav = (1.0 - smoothstep(0.6, 1.05, cl)) * smoothstep(0.42, 0.52, s) * (1.0 - smoothstep(0.955, 0.985, s));
        if (s > 0.42 && length(vec2(p.y - cly, (rho - 0.94) * rs)) < 0.016 + near) hNext = fine;
        if (clav > bone) { bone = clav; cart = 0.0; nb = radial * cq.y + vec3(0.0, 1.0, 0.0) * cq.x; }
      }
      // thoracic spine: vertebral bodies with discs at the rib-head levels, posterior elements behind
      if (abs(vx) < 0.07) {
        float vzc = -0.68 * Zm * uZ;
        float vq = (uRibTop - p.y) / S;
        float fv = fract(vq);
        float inCol = step(-1.5, vq) * step(vq, 12.2) * smoothstep(0.3, 0.55, Zm);   // fades where the trunk ends
        float vb = length(vec2(vx / 0.042, (p.z - vzc) / 0.034));
        float vert = (1.0 - smoothstep(0.7, 1.05, vb)) * smoothstep(0.05, 0.15, fv) * (1.0 - smoothstep(0.85, 0.95, fv)) * inCol;
        float sp = length(vec2(vx / 0.012, (p.z - vzc + 0.06) / 0.03));
        float post = 0.8 * (1.0 - smoothstep(0.6, 1.05, sp)) * smoothstep(0.15, 0.3, fv) * (1.0 - smoothstep(0.65, 0.85, fv)) * inCol;
        float trans = 0.7 * (1.0 - smoothstep(0.6, 1.05, length(vec2((abs(vx) - 0.05) / 0.016, (p.z - vzc + 0.035) / 0.014))))
                      * smoothstep(0.2, 0.32, fv) * (1.0 - smoothstep(0.55, 0.7, fv)) * inCol;   // transverse processes
        float spn = max(vert, max(post, trans));
        if (inCol > 0.0 && length(vec2(vx, p.z - vzc + 0.02)) < 0.075 + near) hNext = fine;
        if (spn > bone) {
          bone = spn; cart = 0.0;
          nb = vert >= max(post, trans) ? vec3(vx / 0.042, 0.0, (p.z - vzc) / 0.034)
                                        : vec3(vx / 0.012, 0.0, (p.z - vzc + 0.06) / 0.03);
        }
      }
      if (bone > 0.003) {
        nb = normalize(nb + vec3(0.0, 0.0, 1e-4));
        float dif = max(dot(nb, Lw), 0.0);
        float spec = pow(max(dot(reflect(-Lw, nb), -rd), 0.0), 24.0);
        float onFilm = 0.82 + 0.36 * smoothstep(0.15, 0.7, d3.b);           // brighter where the film shows bone
        vec3 bc = mix(vec3(1.0, 0.93, 0.8), vec3(0.6, 0.8, 0.95), cart) * (0.3 + 0.85 * dif) * onFilm
                  + vec3(1.0, 0.97, 0.9) * spec * 0.55;
        float bd = bone * (1.0 - 0.6 * cart) * step(-0.03, inside) * smoothstep(0.28, 0.5, Zm) * uBones;
        sig += 48.0 * bd;
        em += 48.0 * bd * bc;
      }
    }

    // lungs: glass pleural surface, translucent parenchyma, vessel tree, disease
    float lt = sh.r;
    float dz = zn - uLungZ;
    float li = lt - abs(dz);
    if (uLungs > 0.0 && (li >= 0.0) != (pL >= 0.0) && i > 0 && lt > 0.015) {
      float lx = (texture(uShape, uv + vec2(e, 0.0)).r - texture(uShape, uv - vec2(e, 0.0)).r) / (2.0 * e);
      float ly = (texture(uShape, uv + vec2(0.0, e)).r - texture(uShape, uv - vec2(0.0, e)).r) / (2.0 * e) / uAspect;
      vec3 n = -normalize(vec3(lx, ly, -sign(dz) / uZ));
      float dif = max(dot(n, Lw), 0.0);
      float spec = pow(max(dot(reflect(-Lw, n), -rd), 0.0), 30.0);
      float fres = pow(1.0 - abs(dot(n, rd)), 2.2);
      float a = uLungs * (0.13 + 0.55 * fres) * (li >= 0.0 ? 1.0 : 0.55);
      vec3 c = vec3(0.32, 0.66, 1.0) * (0.3 + 0.9 * dif) + vec3(0.6, 0.95, 1.0) * fres * 0.8 + vec3(1.0) * spec;
      col += T * a * c;
      T *= 1.0 - a;
    }
    pL = li;
    // lobes: oblique fissure in both lungs (posterior-high to anterior-low), horizontal fissure in the right lung
    float wz = clamp((dz + 0.62) / 1.24, 0.0, 1.0);                     // 0 posterior ... 1 anterior
    float fo = p.y - (uLungTop - Hl * (0.3 + 0.62 * pow(wz, 1.15)));
    float fh = p.y - (uLungTop - Hl * 0.47 + 0.03 * (wz - 0.6));
    bool hok = p.x < uMidX && fo > 0.0;
    if (uLungs > 0.0 && li > 0.012 && lt > 0.04) {
      bool cO = pFo < 5.0 && (fo >= 0.0) != (pFo >= 0.0);
      bool cH = hok && pHok && (fh >= 0.0) != (pFh >= 0.0);
      if (cO || cH) {
        vec3 n = cO ? normalize(vec3(0.0, 1.0, Hl * 0.575 / uZ)) : vec3(0.0, 1.0, 0.0);
        float dif = abs(dot(n, Lw));
        float fres = pow(1.0 - abs(dot(n, rd)), 3.0);
        float a = uLungs * (0.05 + 0.3 * fres);
        col += T * a * vec3(0.55, 0.88, 1.0) * (0.45 + 0.7 * dif);
        T *= 1.0 - a;
      }
    }
    pFo = fo; pFh = fh; pHok = hok;
    if (lt > 0.004) {
      float lin = smoothstep(0.0, 0.05, li);
      // parenchyma: density follows the film itself — white (consolidated / dense) lung is denser in 3D
      float dens = smoothstep(0.38, 0.95, d3.r);
      vec3 lobe = fo < 0.0 ? vec3(0.92, 0.95, 1.12) : ((p.x < uMidX && fh < 0.0) ? vec3(0.82, 1.12, 1.0) : vec3(1.0, 1.03, 1.0));
      sig += (0.35 + 2.6 * dens) * lin * uLungs;
      em += (0.35 + 2.6 * dens) * lin * uLungs * mix(vec3(0.25, 0.42, 0.78), vec3(0.85, 0.9, 1.0), dens) * lobe;

      float n1 = noise3(vec3(uv * 4.5, 1.7)), n2 = noise3(vec3(uv * 4.5 + 9.1, 4.2));
      float w = 0.10 * lt + 0.03;
      float sheet = exp(-pow((dz - lt * (0.6 * n1 - 0.2)) / w, 2.0)) + exp(-pow((dz + lt * (0.6 * n2 - 0.2)) / w, 2.0));
      float ves = pow(d3.g, 1.25) * sheet * lin * uVessels;
      sig += 34.0 * ves;
      em += 34.0 * ves * mix(vec3(1.0, 0.36, 0.36), vec3(0.45, 0.55, 1.0), n2);

      if (uPath > 0.0) {
        float c = texture(uHeat, uv).r * uHasHeat;
        float pb = 0.0;
        for (int k = 0; k < ${MAX_BOX}; k++) {
          if (k >= uNBox) break;
          vec4 b = uBoxes[k];
          vec2 bc = (b.xy + b.zw) * 0.5, bh = (b.zw - b.xy) * 0.5;
          vec2 q = (uv - bc) / max(bh, vec2(1e-3));
          pb = max(pb, 1.0 - smoothstep(0.55, 1.05, length(q)));           // soft ellipsoid inside the AI box
        }
        float core = smoothstep(0.42, 0.95, c);
        float path = max(core, 0.3 * pb * smoothstep(0.15, 0.5, c + 0.25)) * smoothstep(0.0, 0.08, li) * uPath;
        float cloud = noise3(p * 18.0 + vec3(0.0, uTime * 0.15, 0.0)) * 0.6 + noise3(p * 46.0) * 0.4;
        path *= smoothstep(0.25, 0.75, cloud + 0.25 * core);
        sig += 10.0 * path;
        em += 10.0 * path * mix(vec3(1.0, 0.8, 0.28), vec3(1.0, 0.45, 0.1), core) * 1.9 * pulse;   // amber: apart from heart red
      }
    }

    // heart: anterior, between the lungs, beating
    float ht = sh.b * (1.0 + 0.06 * beat);
    float hi = ht - abs(zn - uHeartZ);
    if (uHeart > 0.0 && (hi >= 0.0) != (pH >= 0.0) && i > 0 && ht > 0.015) {
      float hx = (texture(uShape, uv + vec2(e, 0.0)).b - texture(uShape, uv - vec2(e, 0.0)).b) / (2.0 * e);
      float hy = (texture(uShape, uv + vec2(0.0, e)).b - texture(uShape, uv - vec2(0.0, e)).b) / (2.0 * e) / uAspect;
      vec3 n = -normalize(vec3(hx, hy, -sign(zn - uHeartZ) / uZ));
      float dif = max(dot(n, Lw), 0.0);
      float spec = pow(max(dot(reflect(-Lw, n), -rd), 0.0), 22.0);
      float fres = pow(1.0 - abs(dot(n, rd)), 2.0);
      float a = uHeart * (0.2 + 0.4 * fres) * (hi >= 0.0 ? 1.0 : 0.5);
      vec3 c = vec3(0.95, 0.16, 0.24) * (0.3 + 0.85 * dif) * (1.0 + 0.6 * beat);
      // epicardial surface: coronary arteries in their fat grooves, darker cardiac veins
      float cor = 1.0 - abs(2.0 * noise3(p * 21.0 + vec3(0.0, 3.1, 0.0)) - 1.0);
      float vein = 1.0 - abs(2.0 * noise3(p * 44.0 + vec3(5.2, 0.0, 1.3)) - 1.0);
      c = mix(c, vec3(1.0, 0.8, 0.48) * (0.35 + 0.8 * dif), 0.6 * smoothstep(0.9, 0.975, cor));
      c *= 1.0 - 0.4 * smoothstep(0.93, 0.985, vein);
      c += vec3(1.0, 0.7, 0.72) * spec * 0.8 + vec3(1.0, 0.4, 0.45) * fres * 0.4;
      col += T * a * c;
      T *= 1.0 - a;
    }
    pH = hi;
    if (ht > 0.004) {
      float hin = smoothstep(0.0, 0.05, hi) * uHeart;                     // myocardium: solid enough to hide what lies behind
      sig += 3.2 * hin;
      em += 3.2 * hin * vec3(0.42, 0.04, 0.07) * (1.0 + 0.8 * beat);
    }

    // great vessels: aorta (red), pulmonary trunk and arteries (violet-blue), superior vena cava (blue)
    if (uHeart > 0.0 && uNGv > 0 && all(greaterThan(p, uGvMin)) && all(lessThan(p, uGvMax))) {
      float dv = 1e3, kind = 0.0;
      vec3 cp = p;
      for (int k = 0; k < ${MAX_GV}; k++) {
        if (k >= uNGv) break;
        vec3 a = uGvA[k].xyz, ba = uGvB[k].xyz - a;
        vec3 c = a + ba * clamp(dot(p - a, ba) / dot(ba, ba), 0.0, 1.0);
        float d = length(p - c) - uGvA[k].w;
        if (d < dv) { dv = d; cp = c; kind = uGvB[k].w; }
      }
      vec3 vcol = kind < 0.5 ? vec3(0.95, 0.17, 0.2) : (kind < 1.5 ? vec3(0.45, 0.38, 1.0) : vec3(0.25, 0.5, 1.0));
      if (pV < 5.0 && (dv <= 0.0) != (pV <= 0.0)) {
        vec3 n = normalize(p - cp);
        float dif = max(dot(n, Lw), 0.0);
        float spec = pow(max(dot(reflect(-Lw, n), -rd), 0.0), 26.0);
        float fres = pow(1.0 - abs(dot(n, rd)), 2.0);
        float a = uHeart * (0.38 + 0.35 * fres) * (dv <= 0.0 ? 1.0 : 0.4);
        col += T * a * (vcol * (0.3 + 0.85 * dif) + vec3(1.0) * spec * 0.7 + vcol * fres * 0.5);
        T *= 1.0 - a;
      }
      if (abs(dv) < 0.004 + uStep) hNext = min(hNext, max(0.5 * uStep, 0.003));
      pV = dv;
      if (dv < 0.0) { sig += 1.2 * uHeart; em += 1.2 * uHeart * vcol * 0.45; }
    } else {
      pV = 9.0;
    }

    // airway tree (trachea, main and lobar bronchi)
    if (nearAir) {
      float da = 1e3;
      for (int k = 0; k < ${MAX_AIR}; k++) {
        if (k >= uNAir) break;
        da = min(da, sdSeg(p, uAirA[k].xyz, uAirB[k].xyz) - uAirA[k].w);
      }
      float wall = exp(-pow(da / 0.0045, 2.0)) * uAirways;
      float lumen = (1.0 - smoothstep(-0.004, 0.0, da)) * 0.25 * uAirways;
      sig += 14.0 * wall + 2.0 * lumen;
      em += 14.0 * wall * vec3(0.55, 1.0, 0.95) + 2.0 * lumen * vec3(0.2, 0.6, 0.7);
    }

    // scanning beam
    float scan = exp(-pow((p.y - uScanY) / 0.006, 2.0));
    em *= 1.0 + 2.5 * scan;

    if (sig > 1e-4) {
      float a = 1.0 - exp(-sig * h * uGain);
      col += T * a * (em / sig);
      T *= 1.0 - a;
    }
  }
  col = 1.0 - exp(-col * 1.25);      // soft tone-map keeps bright overlaps from clipping
  fragColor = vec4(col, 1.0 - T);
}`;

function labelSprite(text, color) {
  const c = document.createElement("canvas");
  const ctx = c.getContext("2d");
  const font = "600 44px 'JetBrains Mono', monospace";
  ctx.font = font;
  const w = Math.ceil(ctx.measureText(text).width) + 48;
  c.width = w; c.height = 76;
  ctx.font = font;
  ctx.fillStyle = "rgba(5,10,18,0.82)";
  ctx.strokeStyle = color; ctx.lineWidth = 4;
  ctx.beginPath(); ctx.roundRect(2, 2, w - 4, 72, 18); ctx.fill(); ctx.stroke();
  ctx.fillStyle = color; ctx.textBaseline = "middle"; ctx.fillText(text, 24, 40);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
  sp.scale.set(0.062 * (w / 76), 0.062, 1);
  sp.renderOrder = 10;
  return sp;
}

async function loadTex(loader, url) {
  const t = await loader.loadAsync(url);
  t.colorSpace = THREE.NoColorSpace;
  t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
  return t;
}

export const LAYERS = ["skin", "bones", "lungs", "vessels", "airways", "heart", "disease"];

export class XrayViewer {
  constructor(container, opts = {}) {
    this.el = container;
    this.opts = { depth: 0.16, heat: 0.85, sway: true, scan: true, showcase: false, ...opts };
    this.state = { mode: "3d", showHeat: true, showBoxes: true, showGT: true, invert: false };
    this.layers = Object.fromEntries(LAYERS.map(k => [k, 1]));
    this.clock = new THREE.Clock();
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    this.basePR = Math.min(window.devicePixelRatio || 1, 2);
    this.renderer.setPixelRatio(this.basePR);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.el.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(34, 1, 0.01, 50);
    this.camera.position.set(0, -0.05, 2.6);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    Object.assign(this.controls, { enableDamping: true, dampingFactor: 0.08, minDistance: 0.45, maxDistance: 4.5, rotateSpeed: 0.7,
                                   enablePan: !this.opts.showcase });
    this.controls.addEventListener("start", () => { this.userTouched = true; this.camAnim = 0; });
    // the mouse wheel scrolls the page until the user clicks into the viewer (or holds Ctrl) — then it zooms
    const canZoom = !this.opts.showcase;
    this._engaged = false;
    this._onWheel = e => { this.controls.enableZoom = canZoom && (this._engaged || e.ctrlKey); };
    this._onDown = () => { this._engaged = true; };
    this._onLeave = () => { this._engaged = false; };
    this.el.addEventListener("wheel", this._onWheel, { capture: true, passive: true });
    this.el.addEventListener("pointerdown", this._onDown, { capture: true });
    this.el.addEventListener("pointerleave", this._onLeave);
    this.controls.enableZoom = false;

    this.group = new THREE.Group();                 // rotates (sway / turntable)
    this.film = new THREE.Group();                  // relief + flat film
    this.vol = new THREE.Group();                   // anatomy volume
    this.group.add(this.film, this.vol);
    this.scene.add(this.group);
    this.boxGroup = new THREE.Group(); this.gtGroup = new THREE.Group();
    this.film.add(this.boxGroup, this.gtGroup);
    this.cubeGroup = new THREE.Group(); this.gtCubeGroup = new THREE.Group();
    this.vol.add(this.cubeGroup, this.gtCubeGroup);
    this._dust();

    this.target = { grow: 1, cam: null };
    this.grow = 0;
    this.frameMs = 16;
    this._ro = new ResizeObserver(() => this.resize());
    this._ro.observe(this.el);
    this.resize();
    this._raf = requestAnimationFrame(t => this._loop(t));
  }

  _dust() {
    const n = 420, pos = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      pos[i * 3] = (Math.random() - 0.5) * 2.6;
      pos[i * 3 + 1] = (Math.random() - 0.5) * 2.6;
      pos[i * 3 + 2] = (Math.random() - 0.5) * 2.0;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    this.dust = new THREE.Points(g, new THREE.PointsMaterial({ color: 0x4fe3d6, size: 0.006, transparent: true, opacity: 0.45,
                                                                blending: THREE.AdditiveBlending, depthWrite: false }));
    this.scene.add(this.dust);
  }

  /** xray/heat: image URLs. anatomy: {detail, shape, meta} from /api/.../anatomy (optional). */
  async load({ xray, heat = null, boxes = [], gtBoxes = [], anatomy = null }) {
    const loader = new THREE.TextureLoader();
    const tx = await loadTex(loader, xray);
    tx.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
    let th = null;
    if (heat) { try { th = await loadTex(loader, heat); } catch { th = null; } }
    this.aspect = tx.image.height / tx.image.width;
    this.hasHeat = !!th;

    // film
    const geo = new THREE.PlaneGeometry(1, this.aspect, 384, Math.round(384 * this.aspect));
    this.uniforms = {
      uXray: { value: tx }, uHeat: { value: th || tx }, uHasHeat: { value: th ? 1 : 0 },
      uDepth: { value: this.opts.depth }, uGrow: { value: 0 }, uHeatAmt: { value: th ? this.opts.heat : 0 },
      uScan: { value: -1 }, uScanOn: { value: this.opts.scan ? 1 : 0 }, uInvert: { value: 0 }, uTime: { value: 0 },
    };
    const mat = new THREE.ShaderMaterial({ vertexShader: FILM_VERT, fragmentShader: FILM_FRAG, uniforms: this.uniforms,
                                           glslVersion: THREE.GLSL3, transparent: true, side: THREE.DoubleSide });
    this.mesh = new THREE.Mesh(geo, mat);
    this.film.add(this.mesh);
    this._frame();

    // anatomy volume
    if (anatomy) {
      const [td, ts] = await Promise.all([loadTex(loader, anatomy.detail), loadTex(loader, anatomy.shape)]);
      this._buildVolume(td, ts, th, anatomy.meta);
      this.state.mode = "anatomy";
    }
    this.boxes = boxes; this.gtBoxes = gtBoxes;
    this.setBoxes(boxes, gtBoxes);
    this.target.grow = this.state.mode === "3d" ? 1 : 0;
    this.target.cam = this._camFor(this.state.mode);
    this.camAnim = 1;
    this.loadedAt = this.clock.getElapsedTime();
    this._applyVisibility();
    return this;
  }

  _buildVolume(td, ts, th, meta) {
    const A = this.aspect, Z = meta.z_half;
    this.meta = meta;
    const air = (meta.airways || []).slice(0, MAX_AIR);
    const airA = Array.from({ length: MAX_AIR }, (_, i) => air[i] ? new THREE.Vector4(air[i][0], air[i][1], air[i][2], air[i][6]) : new THREE.Vector4());
    const airB = Array.from({ length: MAX_AIR }, (_, i) => air[i] ? new THREE.Vector4(air[i][3], air[i][4], air[i][5], 0) : new THREE.Vector4());
    const amin = new THREE.Vector3(1e3, 1e3, 1e3), amax = new THREE.Vector3(-1e3, -1e3, -1e3);
    air.forEach(s => { for (const k of [0, 3]) { amin.min(new THREE.Vector3(s[k], s[k + 1], s[k + 2])); amax.max(new THREE.Vector3(s[k], s[k + 1], s[k + 2])); } });
    amin.subScalar(0.04); amax.addScalar(0.04);
    const gv = (meta.vessels || []).slice(0, MAX_GV);
    const gvA = Array.from({ length: MAX_GV }, (_, i) => gv[i] ? new THREE.Vector4(gv[i][0], gv[i][1], gv[i][2], gv[i][6]) : new THREE.Vector4());
    const gvB = Array.from({ length: MAX_GV }, (_, i) => gv[i] ? new THREE.Vector4(gv[i][3], gv[i][4], gv[i][5], gv[i][7]) : new THREE.Vector4());
    const gmin = new THREE.Vector3(1e3, 1e3, 1e3), gmax = new THREE.Vector3(-1e3, -1e3, -1e3);
    gv.forEach(s => { for (const k of [0, 3]) { gmin.min(new THREE.Vector3(s[k], s[k + 1], s[k + 2])); gmax.max(new THREE.Vector3(s[k], s[k + 1], s[k + 2])); } });
    gmin.subScalar(0.05); gmax.addScalar(0.05);
    const lb = meta.lung_bbox || [-0.4, 0.3, 0.4, -0.3];
    const ribStep = meta.rib_step || (lb[1] - lb[3]) / 9.5;
    this.vu = {
      uDetail: { value: td }, uShape: { value: ts }, uHeat: { value: th || td }, uHasHeat: { value: th ? 1 : 0 },
      uCam: { value: new THREE.Vector3() }, uBoxMin: { value: new THREE.Vector3(-0.5, -A / 2, -Z) },
      uBoxMax: { value: new THREE.Vector3(0.5, A / 2, Z) }, uAspect: { value: A }, uZ: { value: Z },
      uLungZ: { value: meta.lung_z }, uHeartZ: { value: meta.heart_z }, uMidX: { value: meta.mid_x ?? 0 },
      uTime: { value: 0 }, uClip: { value: 1.0 }, uStep: { value: 1.7 / 200 }, uGain: { value: 0 }, uScanY: { value: -9 },
      uSkin: { value: 1 }, uBones: { value: 1 }, uLungs: { value: 1 }, uVessels: { value: 1 }, uAirways: { value: 1 },
      uHeart: { value: 1 }, uPath: { value: 1 },
      uAirA: { value: airA }, uAirB: { value: airB }, uNAir: { value: air.length }, uAirMin: { value: amin }, uAirMax: { value: amax },
      uBoxes: { value: Array.from({ length: MAX_BOX }, () => new THREE.Vector4()) }, uNBox: { value: 0 },
      uRibTop: { value: meta.rib_top ?? lb[1] + 0.3 * ribStep }, uRibStep: { value: ribStep },
      uLungTop: { value: lb[1] }, uLungBot: { value: lb[3] },
      uGvA: { value: gvA }, uGvB: { value: gvB }, uNGv: { value: gv.length }, uGvMin: { value: gmin }, uGvMax: { value: gmax },
    };
    this.steps = 200;
    const mat = new THREE.ShaderMaterial({ vertexShader: VOL_VERT, fragmentShader: VOL_FRAG, uniforms: this.vu, glslVersion: THREE.GLSL3,
                                           transparent: true, depthWrite: false, side: THREE.BackSide, premultipliedAlpha: true });
    this.volMesh = new THREE.Mesh(new THREE.BoxGeometry(1, A, 2 * Z), mat);
    this.vol.add(this.volMesh);
    // the source film, faintly, behind the reconstruction (a light-box)
    const back = new THREE.Mesh(new THREE.PlaneGeometry(1, A), new THREE.MeshBasicMaterial({
      map: this.uniforms.uXray.value, transparent: true, opacity: 0.16, depthWrite: false }));
    back.position.z = -Z - 0.06;
    this.vol.add(back);
    const edge = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(1.0, A, 2 * Z)),
                                        new THREE.LineBasicMaterial({ color: 0x4fe3d6, transparent: true, opacity: 0.08 }));
    this.vol.add(edge);
  }

  _frame() {   // thin glowing border under the film
    const shape = new THREE.EdgesGeometry(new THREE.PlaneGeometry(1.02, this.aspect + 0.02));
    this.border = new THREE.LineSegments(shape, new THREE.LineBasicMaterial({ color: 0x4fe3d6, transparent: true, opacity: 0.35 }));
    this.border.position.z = -0.004;
    this.film.add(this.border);
  }

  _toPlane(b) {   // normalised image box [x,y,w,h] (top-left origin) -> plane centre + size
    const [x, y, w, h] = b;
    return { cx: x + w / 2 - 0.5, cy: this.aspect * (0.5 - (y + h / 2)), w, h: h * this.aspect };
  }

  _frameBox(b, color, label, dashed, zLift) {
    const g = new THREE.Group();
    const { cx, cy, w, h } = this._toPlane(b);
    const z = this.opts.depth * 0.85 + zLift;
    const pts = [[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2], [-w / 2, -h / 2]]
      .map(([a, c]) => new THREE.Vector3(a, c, 0));
    const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
    const lineMat = dashed
      ? new THREE.LineDashedMaterial({ color, dashSize: 0.018, gapSize: 0.012, transparent: true, opacity: 0.95 })
      : new THREE.LineBasicMaterial({ color, transparent: true, opacity: 1 });
    const line = new THREE.Line(lineGeo, lineMat);
    if (dashed) line.computeLineDistances();
    g.add(line);
    if (!dashed) {
      g.add(new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({
        color, transparent: true, opacity: 0.1, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending })));
      const t = 0.006;
      for (const [px, py, sw, sh] of [[0, h / 2, w, t], [0, -h / 2, w, t], [w / 2, 0, t, h], [-w / 2, 0, t, h]]) {
        const bar = new THREE.Mesh(new THREE.PlaneGeometry(sw, sh), new THREE.MeshBasicMaterial({
          color, transparent: true, opacity: 0.5, blending: THREE.AdditiveBlending, depthWrite: false }));
        bar.position.set(px, py, 0); g.add(bar);
      }
      const pil = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-w / 2, h / 2, 0), new THREE.Vector3(-w / 2, h / 2, -z),
                                                            new THREE.Vector3(w / 2, -h / 2, 0), new THREE.Vector3(w / 2, -h / 2, -z)]);
      g.add(new THREE.LineSegments(pil, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.35 })));
    }
    if (label) {
      const sp = labelSprite(label, dashed ? "#ff4fd8" : "#4fe3d6");
      sp.position.set(-w / 2 + sp.scale.x / 2, dashed ? -h / 2 - 0.045 : h / 2 + 0.045, 0.02);
      g.add(sp);
    }
    g.position.set(cx, cy, z);
    g.userData.baseZ = z;
    return g;
  }

  _cube(b, color, label, dashed) {   // 3D bounding volume through the lung depth
    const { cx, cy, w, h } = this._toPlane(b);
    const Z = this.meta.z_half, zc = this.meta.lung_z * Z, d = 0.62 * Z * 2 * 0.8;
    const g = new THREE.Group();
    const edges = new THREE.EdgesGeometry(new THREE.BoxGeometry(w, h, d));
    const ls = new THREE.LineSegments(edges, dashed
      ? new THREE.LineDashedMaterial({ color, dashSize: 0.016, gapSize: 0.01, transparent: true, opacity: 0.9, depthTest: false })
      : new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.85, depthTest: false }));
    if (dashed) ls.computeLineDistances();
    ls.renderOrder = 5;
    g.add(ls);
    if (label) {
      const sp = labelSprite(label, dashed ? "#ff4fd8" : "#3ddc97");
      sp.position.set(-w / 2 + sp.scale.x / 2, dashed ? -h / 2 - 0.045 : h / 2 + 0.045, d / 2);
      g.add(sp);
    }
    g.position.set(cx, cy, zc);
    return g;
  }

  setBoxes(boxes = [], gtBoxes = []) {
    for (const grp of [this.boxGroup, this.gtGroup, this.cubeGroup, this.gtCubeGroup]) {
      while (grp.children.length) grp.remove(grp.children[0]);
    }
    boxes.forEach(b => this.boxGroup.add(this._frameBox(b.box, 0x3ddc97, `AI ${(b.score * 100).toFixed(0)}%`, false, 0.02)));
    gtBoxes.forEach(b => this.gtGroup.add(this._frameBox(b, 0xff4fd8, "Radiologist", true, 0.035)));
    if (this.vu) {
      boxes.forEach(b => this.cubeGroup.add(this._cube(b.box, 0x3ddc97, `AI ${(b.score * 100).toFixed(0)}%`, false)));
      gtBoxes.forEach(b => this.gtCubeGroup.add(this._cube(b, 0xff4fd8, "Radiologist", true)));
      const arr = this.vu.uBoxes.value;
      boxes.slice(0, MAX_BOX).forEach((b, i) => { const [x, y, w, h] = b.box; arr[i].set(x, 1 - y - h, x + w, 1 - y); });
      this.vu.uNBox.value = Math.min(boxes.length, MAX_BOX);
    }
    this._applyVisibility();
  }

  set(key, val) {
    this.state[key] = val;
    if (key === "mode") {
      this.target.grow = val === "3d" ? 1 : 0;
      this.target.cam = this._camFor(val);
      this.camAnim = 1;
      this.userTouched = false;
      if (val === "anatomy") this.loadedAt = this.clock.getElapsedTime();
    }
    this._applyVisibility();
  }

  setLayer(name, on) {
    this.layers[name] = on ? 1 : 0;
    this._applyVisibility();
  }

  setClip(v) { if (this.vu) this.vu.uClip.value = v; }
  setDepth(v) { this.opts.depth = v; if (this.uniforms) this.uniforms.uDepth.value = v; this._liftBoxes(); }
  setHeat(v) { this.opts.heat = v; this._applyVisibility(); }
  setSway(v) { this.opts.sway = v; }
  resetView() { this.userTouched = false; this.target.cam = this._camFor(this.state.mode); this.camAnim = 1; this.controls.target.set(0, 0, 0); }

  _camFor(mode) {   // distance that fits the whole film (plus margin) in the current viewport
    const half = 0.5 * Math.max(1, this.aspect || 1) * 1.12;
    const t = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    const d = half / t / Math.min(1, this.camera.aspect);
    if (mode === "anatomy") {
      const az = -0.5, el = 0.16, r = d * 1.12;
      return new THREE.Vector3(Math.sin(az) * Math.cos(el) * r, Math.sin(el) * r, Math.cos(az) * Math.cos(el) * r);
    }
    return mode === "3d" ? new THREE.Vector3(0, -0.52 * d, 0.86 * d) : new THREE.Vector3(0, 0, d);
  }

  _liftBoxes() {
    for (const grp of [this.boxGroup, this.gtGroup]) grp.children.forEach(g => {
      g.userData.baseZ = this.opts.depth * 0.85 + (grp === this.gtGroup ? 0.035 : 0.02);
    });
  }

  _applyVisibility() {
    if (!this.uniforms) return;
    const anat = this.state.mode === "anatomy" && !!this.vu;
    this.film.visible = !anat;
    this.vol.visible = anat;
    this.uniforms.uHeatAmt.value = this.state.showHeat && this.hasHeat ? this.opts.heat : 0;
    this.uniforms.uInvert.value = this.state.invert ? 1 : 0;
    this.boxGroup.visible = this.cubeGroup.visible = this.state.showBoxes;
    this.gtGroup.visible = this.gtCubeGroup.visible = this.state.showGT;
    if (this.vu) {
      const L = this.layers, u = this.vu;
      u.uSkin.value = L.skin; u.uBones.value = L.bones; u.uLungs.value = L.lungs; u.uVessels.value = L.vessels;
      u.uAirways.value = L.airways; u.uHeart.value = L.heart;
      u.uPath.value = L.disease && this.state.showHeat ? 0.25 + 0.75 * this.opts.heat / 0.85 : 0;
    }
  }

  scanOnce() { this.scanStart = this.clock.getElapsedTime(); }

  resize() {
    const w = this.el.clientWidth || 300, h = this.el.clientHeight || 300;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    if (!this.userTouched) { this.target.cam = this._camFor(this.state.mode); this.camAnim = 1; }
  }

  _adapt(dtMs) {   // keep the ray-marcher interactive on slower GPUs
    this.frameMs = this.frameMs * 0.92 + dtMs * 0.08;
    if (!this.vu || this.state.mode !== "anatomy") return;
    // fewer ray steps first (fine steps near bones/vessels keep thin anatomy), then a lower render resolution
    const now = performance.now(), pr = this.renderer.getPixelRatio(), calm = now - (this._prAt || 0);
    if (this.frameMs > 34 && this.steps > 112) this.steps -= 6;
    else if (this.frameMs > 34 && pr > 0.7 && calm > 900) { this.renderer.setPixelRatio(Math.max(0.7, pr - 0.15)); this._prAt = now; }
    else if (this.frameMs < 20 && pr < this.basePR && calm > 1500) { this.renderer.setPixelRatio(Math.min(this.basePR, pr + 0.15)); this._prAt = now; }
    else if (this.frameMs < 18 && this.steps < 260) this.steps += 2;
    this.vu.uStep.value = 1.7 / this.steps;
  }

  _loop(now) {
    if (this.dead) return;
    this._raf = requestAnimationFrame(t => this._loop(t));
    if (this._last !== undefined) this._adapt(Math.min(200, now - this._last));
    this._last = now;
    const t = this.clock.getElapsedTime();
    const since = t - (this.loadedAt || 0);
    if (this.uniforms) {
      this.uniforms.uTime.value = t;
      this.grow += ((this.target.grow) - this.grow) * 0.05;
      this.uniforms.uGrow.value = this.grow * Math.min(1, since / 1.2);
      const st = this.scanStart ?? this.loadedAt;
      const p = (t - st) / 2.4;
      const loopP = this.opts.showcase ? ((t - st) % 6) / 2.4 : p;
      this.uniforms.uScan.value = loopP <= 1 ? 1 - loopP : -1;
      if (!this.opts.showcase && p > 1 && (t - st) > 9) this.scanStart = t;
    }
    const anat = this.vu && this.state.mode === "anatomy";
    if (anat) {
      const u = this.vu;
      u.uTime.value = t;
      u.uGain.value = Math.min(1, since / 1.6) ** 2;                               // materialise
      const A = this.aspect, sp = ((t - (this.loadedAt || 0)) % 7) / 2.2;          // scanning beam top -> bottom
      u.uScanY.value = sp <= 1 ? A / 2 - sp * A : -9;
      this.volMesh.updateMatrixWorld();
      u.uCam.value.copy(this.volMesh.worldToLocal(this.camera.position.clone()));
    }
    if (this.camAnim && this.target.cam) {
      this.camera.position.lerp(this.target.cam, 0.045);
      if (this.camera.position.distanceTo(this.target.cam) < 0.002) this.camAnim = 0;
    }
    const lift = this.grow;
    for (const grp of [this.boxGroup, this.gtGroup]) grp.children.forEach((g, i) => {
      g.position.z = 0.012 + (g.userData.baseZ - 0.012) * lift + Math.sin(t * 1.6 + i) * 0.004 * lift;
    });
    if (this.opts.sway && !this.userTouched) {
      if (anat) {   // slow turntable so the depth reads immediately
        this.group.rotation.y = Math.sin(t * 0.22) * 0.85;
        this.group.rotation.x = Math.sin(t * 0.17) * 0.06;
      } else {
        this.group.rotation.y = Math.sin(t * 0.35) * 0.22 * this.grow;
        this.group.rotation.x = Math.sin(t * 0.27) * 0.05 * this.grow;
      }
    } else if (!this.userTouched) {
      this.group.rotation.y *= 0.95; this.group.rotation.x *= 0.95;
    }
    this.dust.rotation.z = t * 0.01;
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  screenshot() { this.renderer.render(this.scene, this.camera); return this.renderer.domElement.toDataURL("image/png"); }

  dispose() {
    this.dead = true;
    cancelAnimationFrame(this._raf);
    this._ro.disconnect();
    this.controls.dispose();
    const seen = new Set();
    this.scene.traverse(o => { o.geometry?.dispose?.(); if (o.material) { o.material.map?.dispose?.(); o.material.dispose?.(); } });
    for (const u of [this.uniforms, this.vu]) Object.values(u || {}).forEach(x => { const v = x.value; if (v?.isTexture && !seen.has(v)) { seen.add(v); v.dispose(); } });
    this.renderer.dispose();
    this.renderer.forceContextLoss?.();
    this.renderer.domElement.remove();
  }
}
