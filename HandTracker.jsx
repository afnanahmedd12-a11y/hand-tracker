import { useEffect, useRef, useState } from "react";
import { FilesetResolver, HandLandmarker, FaceLandmarker, ImageSegmenter } from "@mediapipe/tasks-vision";

/**
 * HandTracker
 *
 * A live webcam effect built on a single canvas:
 *  - The circle is pinned to the middle of the screen. Outside it, the camera image moves normally.
 *  - "Line portrait" mode (default): inside the circle your camera image is hidden and you are drawn only
 *    with lines in your exact silhouette (a body segmentation model finds your outline). The long
 *    filaments are anchored on points inside that silhouette, so they are connected to you.
 *  - Raise an open palm  -> the circle opens, flashes, and fills with red string-art filaments.
 *  - Make a fist         -> the filaments fly outward, the circle empties, then closes and disappears.
 *  - Invisible anchor points are pinned to your face (eyes, brows, nose, lips, cheeks, jaw ...) and your
 *    neck, and every filament is attached to one of them. When you move, the lines are pulled along with you and
 *    stretch; when a part of you leaves the circle, its lines retract and disappear.
 *  - The face inside the circle becomes a spider-web mask (fabric texture, shading, angled lenses) in a
 *    choice of color schemes.
 *    The web is attached to your face, so it follows your head, and the filaments stay on top of it.
 *  - Peace sign (index + middle finger) switches to the next color style.
 *  - Coverage can be the face only or the full head and neck; the pattern can be a web, hex grid or grid.
 *  - Quality is automatic: if your computer is slow, it draws fewer lines to keep the frame rate up.
 *  - A faint face-mesh "scan" with a sweeping beam runs inside the circle.
 *  - Every detected hand (up to two) gets a skeleton: lines along the bones and markers on the joints.
 *  - A Record button saves what you see (camera + effect) as a video file.
 *
 * Install:  npm i @mediapipe/tasks-vision
 * Camera access needs https:// or http://localhost.
 */

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const HAND_MODEL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const FACE_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

const SEG_MODEL =
  "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite";
const GRID_W = 256; // resolution of the stored body silhouette
const GRID_H = 144;

// ---- Tunable settings -------------------------------------------------------
const STRAND_COUNT = 3600; // number of filaments (lower this on slow machines)
const ALPHA_SCALE = 0.75; // keeps the dense weave from turning into a solid red blob
const BUCKETS = 8; // filaments are drawn in color buckets for speed
const FACE_SCALE = 1.9; // circle radius relative to the face (1 = hugs the face)
const HOLD_TIME = 0.3; // seconds a gesture must be held before it triggers
const SHOW_MESH = true; // faint face-mesh scan inside the circle

// Face-mesh landmark indices where the dots are pinned.
// 10 forehead, 9/168/6 brow bridge, 1/4 nose, 33/133/362/263 eye corners, 468/473 irises,
// 70/105/107 and 300/334/336 brows, 50/205 and 280/425 cheeks, 61/291 mouth corners,
// 0/13/14/17 lips, 152 chin, 172/397 jaw, 127/356 and 234/454 temples and ears.
const ANCHOR_IDX = [
  10, 9, 168, 6, 1, 4, 33, 133, 468, 362, 263, 473, 70, 105, 107, 300, 334, 336, 50, 205, 280, 425, 61, 291, 0, 13, 14,
  17, 152, 172, 397, 127, 356, 234, 454,
];
const LANDMARK_COUNT = 478;

// Hand skeleton: pairs of landmark indices that form the bones of a hand.
const HAND_BONES = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];
const FINGERTIPS = [4, 8, 12, 16, 20];
const MAX_HANDS = 2;

// Face-mesh outline used by the mask: the face oval (an ordered loop of landmark indices).
const FACE_OVAL = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
  172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
];
// Web geometry: spokes and rings (ring radius in half face sizes).
const WEB_SPOKES = 16;
const WEB_RINGS = [0.16, 0.3, 0.46, 0.64, 0.85, 1.1, 1.4];

// Number of filaments drawn at each quality level (index 0 is the best).
const QUALITY_LEVELS = [3600, 2400, 1200, 600];
const QUALITY_OPTIONS = [
  ["auto", "Auto"],
  ["0", "Ultra (3600 lines)"],
  ["1", "High (2400 lines)"],
  ["2", "Medium (1200 lines)"],
  ["3", "Low (600 lines)"],
];
const PATTERN_OPTIONS = [
  ["web", "Spider web"],
  ["hex", "Hex grid"],
  ["grid", "Diagonal grid"],
  ["none", "No pattern"],
];
const COVERAGE_OPTIONS = [
  ["head", "Full head and neck"],
  ["face", "Face only"],
];

// Neck anchors do not exist in the face mesh, so they are derived from the chin and the head direction.
// [f, g]: f = distance below the chin (in "chin-to-forehead" lengths), g = sideways offset (in face widths).
const NECK_DEFS = [
  [0.15, -0.45], [0.15, 0.45], [0.25, 0], [0.3, -0.3], [0.3, 0.3],
  [0.5, 0], [0.55, -0.3], [0.55, 0.3], [0.55, -0.48], [0.55, 0.48],
  [0.8, 0], [0.8, -0.35], [0.8, 0.35],
];
const TOTAL_ANCHORS = ANCHOR_IDX.length + NECK_DEFS.length;
// -----------------------------------------------------------------------------

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const lerp = (a, b, k) => a + (b - a) * k;
const smooth = (x) => x * x * (3 - 2 * x);

const rng = (seed) => {
  let s = seed;
  return () => ((s = (s * 16807) % 2147483647) - 1) / 2147483646;
};

// Deterministic strand data so the weave stays stable between frames.
const STRANDS = (() => {
  const rnd = rng(4242);
  return Array.from({ length: STRAND_COUNT }, (_, i) => {
    const tone = rnd();
    const headPart = rnd() < 0.55;
    return {
      angle: ((i * 0.6180339887) % 1) * Math.PI * 2 + (rnd() - 0.5) * 0.02,
      anchor: Math.floor(rnd() * TOTAL_ANCHORS),
      tone,
      bucket: Math.min(BUCKETS - 1, Math.floor(tone * BUCKETS)),
      bend: (rnd() - 0.5) * 0.55,
      phase: rnd() * Math.PI * 2,
      // Anchor in "face units": fa across (half face widths), fb up (half face heights, 0 = between the eyes).
      // Head/neck region or shoulders/chest region; only the points that fall inside your silhouette are drawn.
      fa: headPart ? (rnd() * 2 - 1) * 1.4 : (rnd() * 2 - 1) * 3.0,
      fb: headPart ? rnd() * 3.9 - 2.4 : rnd() * 2.0 - 3.8,
    };
  });
})();

const BUCKET_LISTS = Array.from({ length: BUCKETS }, () => []);
STRANDS.forEach((s, i) => BUCKET_LISTS[s.bucket].push(i));

// Color schemes. base = center of the mask, side = panels toward the ears, web = web lines,
// lens = lens tint, strand = three-stop palette for the filaments (dark -> mid -> bright).
const THEMES = {
  suit: {
    label: "Red and blue",
    base: [222, 28, 38], side: [28, 72, 205], web: [8, 4, 20], webHi: [170, 190, 255], lens: [245, 248, 255],
    strand: [[20, 0, 10], [120, 14, 60], [255, 95, 110]],
  },
  classic: {
    label: "Classic red",
    base: [222, 28, 38], side: [222, 28, 38], web: [12, 0, 4], webHi: [255, 120, 120], lens: [245, 248, 255],
    strand: [[25, 0, 6], [150, 8, 22], [255, 90, 95]],
  },
  iron: {
    label: "Red and gold",
    base: [200, 22, 32], side: [235, 175, 45], web: [40, 10, 0], webHi: [255, 235, 170], lens: [255, 250, 235],
    strand: [[40, 8, 0], [170, 60, 20], [255, 200, 90]],
  },
  miles: {
    label: "Black and red",
    base: [16, 16, 20], side: [16, 16, 20], web: [225, 30, 42], webHi: [255, 150, 150], lens: [255, 255, 255],
    strand: [[60, 0, 10], [200, 20, 40], [255, 110, 110]],
  },
  symbiote: {
    label: "Symbiote black",
    base: [8, 8, 10], side: [26, 26, 34], web: [110, 112, 125], webHi: [220, 225, 240], lens: [255, 255, 255],
    strand: [[20, 20, 26], [90, 92, 110], [220, 225, 245]],
  },
  neon: {
    label: "Neon purple and cyan",
    base: [130, 40, 225], side: [0, 205, 230], web: [10, 0, 35], webHi: [210, 240, 255], lens: [245, 255, 255],
    strand: [[30, 0, 70], [120, 40, 220], [0, 225, 240]],
  },
};

function bucketStyle(pal, b) {
  const t = (b + 0.5) / BUCKETS;
  const mixc = (x, y, k) => [lerp(x[0], y[0], k), lerp(x[1], y[1], k), lerp(x[2], y[2], k)];
  const c = t < 0.5 ? mixc(pal[0], pal[1], t / 0.5) : mixc(pal[1], pal[2], (t - 0.5) / 0.5);
  return { r: c[0] | 0, g: c[1] | 0, b: c[2] | 0, alpha: (0.26 + t * 0.2) * ALPHA_SCALE, width: 0.55 + (b % 3) * 0.25 };
}
const STYLE_SETS = Object.fromEntries(
  Object.entries(THEMES).map(([k, th]) => [k, Array.from({ length: BUCKETS }, (_, b) => bucketStyle(th.strand, b))])
);

async function createTask(Cls, fileset, model, extra) {
  for (const delegate of ["GPU", "CPU"]) {
    try {
      return await Cls.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: model, delegate },
        runningMode: "VIDEO",
        ...extra,
      });
    } catch (e) {
      if (delegate === "CPU") throw e;
    }
  }
  return null;
}

const selectStyle = {
  background: "#2a1418",
  color: "#f1dcd8",
  border: "1px solid #7a2a34",
  borderRadius: 6,
  padding: "5px 8px",
};

const buttonStyle = {
  background: "#2a1418",
  color: "#f1dcd8",
  border: "1px solid #7a2a34",
  padding: "7px 18px",
  borderRadius: 6,
  fontSize: 14,
  cursor: "pointer",
};

export default function HandTracker() {
  const canvasRef = useRef(null);
  const videoRef = useRef(null);
  const [status, setStatus] = useState("idle"); // idle | loading | ready | error
  const [started, setStarted] = useState(false);
  const [error, setError] = useState("");
  const [hud, setHud] = useState({ key: "", phase: "idle", palm: "none", hands: 0, face: false, lines: STRAND_COUNT, seg: false });
  const [gestures, setGestures] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [size, setSize] = useState(1);

  const [recording, setRecording] = useState(false);
  const [recSeconds, setRecSeconds] = useState(0);
  const [withMic, setWithMic] = useState(false);
  const [recError, setRecError] = useState("");
  const [clip, setClip] = useState(null); // { url, name } of the last recording
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const micRef = useRef(null);

  const cmdRef = useRef(null);
  const [inside, setInside] = useState("portrait");
  const insideRef = useRef("portrait");
  const [camMix, setCamMix] = useState(0);
  const camMixRef = useRef(0);
  const [coverage, setCoverage] = useState("head");
  const coverageRef = useRef("head");
  const [pattern, setPattern] = useState("web");
  const patternRef = useRef("web");
  const [quality, setQuality] = useState("auto");
  const qualityRef = useRef("auto");
  const [toast, setToast] = useState("");
  const [theme, setTheme] = useState("suit");
  const themeRef = useRef("suit");
  const [mask, setMask] = useState(0.75);
  const maskRef = useRef(0.75);
  const [showHands, setShowHands] = useState(true);
  const showHandsRef = useRef(true);
  const gestureRef = useRef(true);
  const speedRef = useRef(1);
  const sizeRef = useRef(1);
  gestureRef.current = gestures;
  maskRef.current = mask;
  themeRef.current = theme;
  coverageRef.current = coverage;
  insideRef.current = inside;
  camMixRef.current = camMix;
  patternRef.current = pattern;
  qualityRef.current = quality;
  showHandsRef.current = showHands;
  speedRef.current = speed;
  sizeRef.current = size;

  const pickMimeType = () => {
    if (typeof MediaRecorder === "undefined") return "";
    const types = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"];
    return types.find((t) => MediaRecorder.isTypeSupported(t)) || "";
  };

  const startRecording = async () => {
    const canvas = canvasRef.current;
    if (!canvas || recorderRef.current) return;
    setRecError("");
    if (typeof MediaRecorder === "undefined" || typeof canvas.captureStream !== "function") {
      setRecError("Recording is not supported in this browser. Try Chrome or Edge.");
      return;
    }
    const stream = canvas.captureStream(30);
    if (withMic) {
      try {
        const mic = await navigator.mediaDevices.getUserMedia({ audio: true });
        micRef.current = mic;
        mic.getAudioTracks().forEach((t) => stream.addTrack(t));
      } catch (e) {
        // Continue without audio if the microphone is not available.
      }
    }
    const mime = pickMimeType();
    let rec;
    try {
      rec = new MediaRecorder(stream, mime ? { mimeType: mime, videoBitsPerSecond: 8000000 } : undefined);
    } catch (e) {
      setRecError("Could not start recording in this browser.");
      return;
    }
    rec.onerror = () => {
      setRecError("Recording failed. Please try again.");
      setRecording(false);
      recorderRef.current = null;
    };
    chunksRef.current = [];
    rec.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) chunksRef.current.push(e.data);
    };
    rec.onstop = () => {
      if (!chunksRef.current.length) {
        setRecError("The recording was empty. Please try again.");
        recorderRef.current = null;
        return;
      }
      const type = rec.mimeType || mime || "video/webm";
      const blob = new Blob(chunksRef.current, { type });
      const url = URL.createObjectURL(blob);
      const ext = type.includes("mp4") ? "mp4" : "webm";
      const name = `hand-tracker-${new Date().toISOString().replace(/[:.]/g, "-")}.${ext}`;
      setClip((prev) => {
        if (prev) URL.revokeObjectURL(prev.url);
        return { url, name };
      });
      // Save the file right away.
      const link = document.createElement("a");
      link.href = url;
      link.download = name;
      document.body.appendChild(link);
      link.click();
      link.remove();
      if (micRef.current) {
        micRef.current.getTracks().forEach((t) => t.stop());
        micRef.current = null;
      }
      recorderRef.current = null;
    };
    rec.start(500);
    recorderRef.current = rec;
    setRecSeconds(0);
    setRecording(true);
  };

  const stopRecording = () => {
    const rec = recorderRef.current;
    if (rec && rec.state !== "inactive") rec.stop();
    setRecording(false);
  };

  // Recording timer.
  useEffect(() => {
    if (!recording) return undefined;
    const id = setInterval(() => setRecSeconds((n) => n + 1), 1000);
    return () => clearInterval(id);
  }, [recording]);

  // Stop recording and release the microphone when the component unmounts.
  useEffect(
    () => () => {
      const rec = recorderRef.current;
      if (rec && rec.state !== "inactive") rec.stop();
      if (micRef.current) micRef.current.getTracks().forEach((t) => t.stop());
    },
    []
  );

  // Space bar toggles the effect.
  useEffect(() => {
    const onKey = (e) => {
      if (e.code === "Space") {
        e.preventDefault();
        cmdRef.current = "toggle";
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    if (!started) return undefined;
    let cancelled = false;
    let raf = 0;
    let stream = null;
    let hand = null;
    let face = null;
    let ro = null;
    let segmenter = null;
    let toastTimer = 0;
    const showToast = (msg) => {
      setToast(msg);
      clearTimeout(toastTimer);
      toastTimer = setTimeout(() => setToast(""), 1600);
    };

    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    const video = videoRef.current;

    // Off-screen canvases: the body silhouette (video resolution) and a layer for the line portrait.
    const segCanvas = document.createElement("canvas");
    segCanvas.width = GRID_W;
    segCanvas.height = GRID_H;
    const segCtx = segCanvas.getContext("2d");
    const segImg = segCtx.createImageData(GRID_W, GRID_H);
    const layer = document.createElement("canvas");
    const lctx = layer.getContext("2d");
    const TESS = FaceLandmarker.FACE_LANDMARKS_TESSELATION || [];

    const S = {
      phase: "idle", // idle | opening | active | releasing | empty | closing
      open: 0, // circle growth 0..1
      amount: 0, // filament growth 0..1
      release: 0, // filaments flying out 0..1
      emptyT: 0,
      cx: 0,
      cy: 0,
      R: 0,
      // hand
      hasHand: false,
      anyOpen: false, // at least one hand shows an open palm
      anyFist: false, // at least one hand makes a fist
      anyPeace: false, // at least one hand shows a peace sign
      seg: new Uint8Array(GRID_W * GRID_H), // 1 where the body is
      segOk: false,
      personVal: 1,
      faceNX: 0.5,
      faceNY: 0.5,
      peaceT: 0,
      peaceArmed: false,
      limit: STRAND_COUNT, // how many filaments are drawn right now
      level: 0, // current automatic quality level
      fpsEma: 60,
      lowT: 0,
      cool: 0,
      handCount: 0,
      rawHands: Array.from({ length: MAX_HANDS }, () => new Float32Array(42)),
      hpts: Array.from({ length: MAX_HANDS }, () => new Float32Array(42)),
      handReady: [false, false],
      palmT: 0,
      fistT: 0,
      armed: false,
      // face
      hasFace: false,
      fcx: 0,
      fcy: 0,
      fcr: 0,
      lagX: 0,
      lagY: 0,
      rawPts: new Float32Array(LANDMARK_COUNT * 2),
      pts: new Float32Array(LANDMARK_COUNT * 2),
      anchors: Array.from({ length: TOTAL_ANCHORS }, () => ({ x: 0, y: 0 })),
      pull: { x: 0, y: 0 },
      spread: 0,
    };

    const dims = { W: 0, H: 0, dpr: 1 };
    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      dims.dpr = dpr;
      dims.W = canvas.clientWidth * dpr;
      dims.H = canvas.clientHeight * dpr;
      canvas.width = dims.W;
      canvas.height = dims.H;
      layer.width = dims.W;
      layer.height = dims.H;
    };

    // "Cover" fit of the video into the canvas.
    const cover = () => {
      const vw = video.videoWidth || 1280;
      const vh = video.videoHeight || 720;
      const sc = Math.max(dims.W / vw, dims.H / vh);
      const w = vw * sc;
      const h = vh * sc;
      return { vw, vh, sc, w, h, ox: (dims.W - w) / 2, oy: (dims.H - h) / 2 };
    };

    const drawVideo = () => {
      const c = cover();
      ctx.save();
      ctx.translate(dims.W, 0);
      ctx.scale(-1, 1); // mirror like a selfie camera
      ctx.drawImage(video, c.ox, c.oy, c.w, c.h);
      ctx.restore();
    };

    // ---------------------------------------------------------------- drawing
    // Line portrait: dense diagonal hatching that exists only inside your silhouette.
    const drawPortrait = (a, cx, cy, R, time) => {
      if (a < 0.01) return;
      const { W, H, dpr } = dims;
      const th = THEMES[themeRef.current] || THEMES.suit;
      const rgb = (c, k) => `rgba(${c[0]},${c[1]},${c[2]},${k})`;
      lctx.globalCompositeOperation = "source-over";
      lctx.clearRect(0, 0, W, H);
      lctx.lineCap = "butt";
      const spacing = 5 * dpr;
      const span = R * 1.6;
      const count = Math.ceil(span / spacing);
      const drift = (time * 12 * dpr) % spacing;
      [
        [0.62, th.strand[2], 0.8],
        [-0.62, th.strand[1], 0.55],
      ].forEach(([ang, col, al]) => {
        const dx = Math.cos(ang);
        const dy = Math.sin(ang);
        const nx = -dy;
        const ny = dx;
        lctx.beginPath();
        for (let k = -count; k <= count; k++) {
          const d = k * spacing + drift;
          const px = cx + nx * d;
          const py = cy + ny * d;
          lctx.moveTo(px - dx * span, py - dy * span);
          lctx.lineTo(px + dx * span, py + dy * span);
        }
        lctx.strokeStyle = rgb(col, al);
        lctx.lineWidth = 1.2 * dpr;
        lctx.stroke();
      });

      // Keep only the part that lies inside your silhouette.
      lctx.globalCompositeOperation = "destination-in";
      if (S.segOk) {
        const c = cover();
        lctx.save();
        lctx.translate(W, 0);
        lctx.scale(-1, 1);
        try {
          lctx.filter = `blur(${1.6 * dpr}px)`;
        } catch (e) {
          // Blur is not available everywhere; the edge is just a little sharper.
        }
        lctx.drawImage(segCanvas, c.ox, c.oy, c.w, c.h);
        lctx.restore();
        lctx.filter = "none";
      } else if (S.hasFace) {
        // Fallback when the body model is not available: use the face outline only.
        lctx.beginPath();
        FACE_OVAL.forEach((idx, i) => {
          if (i === 0) lctx.moveTo(S.pts[idx * 2], S.pts[idx * 2 + 1]);
          else lctx.lineTo(S.pts[idx * 2], S.pts[idx * 2 + 1]);
        });
        lctx.closePath();
        lctx.fillStyle = "#fff";
        lctx.fill();
      } else {
        lctx.globalCompositeOperation = "source-over";
        lctx.clearRect(0, 0, W, H);
        return;
      }
      lctx.globalCompositeOperation = "source-over";

      ctx.globalAlpha = Math.min(1, a * 1.2);
      ctx.drawImage(layer, 0, 0);
      ctx.globalAlpha = 1;
    };

    // Fabric weave tile for the mask texture (a fine diamond lattice with a light and a dark edge).
    const weave = (() => {
      const c = document.createElement("canvas");
      c.width = 12;
      c.height = 12;
      const g = c.getContext("2d");
      const diamond = (dy) => {
        g.beginPath();
        g.moveTo(0, 6 + dy);
        g.lineTo(6, 0 + dy);
        g.lineTo(12, 6 + dy);
        g.lineTo(6, 12 + dy);
        g.closePath();
        g.stroke();
      };
      g.lineWidth = 1;
      g.strokeStyle = "rgba(255,255,255,0.28)";
      diamond(1);
      g.strokeStyle = "rgba(0,0,0,0.42)";
      diamond(0);
      return ctx.createPattern(c, "repeat");
    })();

    // Spider-web mask over the face: colored fabric with texture, shading, highlights, web and lenses.
    // Everything is built from face landmarks, so it follows and turns with your head.
    const drawMask = (a) => {
      const m = maskRef.current;
      if (!S.hasFace || m < 0.02 || a < 0.01) return;
      const th = THEMES[themeRef.current] || THEMES.suit;
      const p = S.pts;
      const al = a * m;
      const dpr = dims.dpr;
      const rgb = (c, k = 1) => `rgba(${c[0]},${c[1]},${c[2]},${k})`;
      const pt = (i) => [p[i * 2], p[i * 2 + 1]];

      // Face frame: center between the eyes, half-width vector, half-height vector.
      const [cx0, cy0] = pt(168);
      const svx = (p[454 * 2] - p[234 * 2]) * 0.5;
      const svy = (p[454 * 2 + 1] - p[234 * 2 + 1]) * 0.5;
      const uvx = (p[10 * 2] - p[152 * 2]) * 0.5;
      const uvy = (p[10 * 2 + 1] - p[152 * 2 + 1]) * 0.5;
      const faceW = Math.hypot(svx, svy) * 2;
      const faceH = Math.hypot(uvx, uvy) * 2;

      // Mask outline. "head" stretches the face oval up over the hair and down over the neck.
      const fullHead = coverageRef.current === "head";
      const sUx = svx / (Math.hypot(svx, svy) || 1);
      const sUy = svy / (Math.hypot(svx, svy) || 1);
      const uUx = uvx / (Math.hypot(uvx, uvy) || 1);
      const uUy = uvy / (Math.hypot(uvx, uvy) || 1);
      const oval = new Path2D();
      FACE_OVAL.forEach((idx, i) => {
        let x = p[idx * 2];
        let y = p[idx * 2 + 1];
        if (fullHead) {
          const dx = x - cx0;
          const dy = y - cy0;
          let aa = (dx * sUx + dy * sUy) / (faceW / 2);
          let bb = (dx * uUx + dy * uUy) / (faceH / 2);
          if (bb >= 0) {
            aa *= 1.18;
            bb *= 1.55;
          } else {
            const k = clamp((-bb - 0.4) / 0.6);
            bb -= 0.95 * k;
            aa *= 1 - 0.18 * k;
          }
          x = cx0 + svx * aa + uvx * bb;
          y = cy0 + svy * aa + uvy * bb;
        }
        if (i === 0) oval.moveTo(x, y);
        else oval.lineTo(x, y);
      });
      oval.closePath();

      ctx.save();
      ctx.clip(oval);

      // 1) Colored fabric: center color with side panels. Multiply keeps the skin form visible.
      const [lx, ly] = pt(234);
      const [rx, ry] = pt(454);
      const panels = ctx.createLinearGradient(lx, ly, rx, ry);
      panels.addColorStop(0, rgb(th.side));
      panels.addColorStop(0.22, rgb(th.side));
      panels.addColorStop(0.42, rgb(th.base));
      panels.addColorStop(0.58, rgb(th.base));
      panels.addColorStop(0.78, rgb(th.side));
      panels.addColorStop(1, rgb(th.side));
      ctx.globalCompositeOperation = "multiply";
      ctx.globalAlpha = Math.min(1, al * 1.1);
      ctx.fillStyle = panels;
      ctx.fill(oval);
      ctx.globalCompositeOperation = "source-over";
      ctx.globalAlpha = 0.34 * al;
      ctx.fill(oval);
      ctx.globalAlpha = 1;

      // 2) Fabric weave, scaled and rotated with the face.
      if (weave) {
        const sx = svx / (Math.hypot(svx, svy) || 1);
        const sy = svy / (Math.hypot(svx, svy) || 1);
        const ux = uvx / (Math.hypot(uvx, uvy) || 1);
        const uy = uvy / (Math.hypot(uvx, uvy) || 1);
        const k = faceW / (40 * 12);
        try {
          weave.setTransform(new DOMMatrix([sx * k, sy * k, ux * k, uy * k, cx0, cy0]));
        } catch (e) {
          // Pattern transforms are not available in every browser; the texture just stays still.
        }
        ctx.globalAlpha = 0.85 * al;
        ctx.fillStyle = weave;
        ctx.fill(oval);
        ctx.globalAlpha = 1;
      }

      // 3) Form shadow toward the edge of the face, so the mask looks rounded.
      const shade = ctx.createRadialGradient(cx0, cy0, faceH * 0.26, cx0, cy0, faceH * 0.7);
      shade.addColorStop(0, "rgba(0,0,0,0)");
      shade.addColorStop(1, `rgba(0,0,0,${0.55 * al})`);
      ctx.fillStyle = shade;
      ctx.fill(oval);

      // 4) Soft highlights on forehead, nose, cheeks and chin; soft shadows around mouth and nostrils.
      const spot = (i, r, color, k) => {
        const [x, y] = pt(i);
        const g = ctx.createRadialGradient(x, y, 0, x, y, r);
        g.addColorStop(0, `rgba(${color},${k * al})`);
        g.addColorStop(1, `rgba(${color},0)`);
        ctx.fillStyle = g;
        ctx.fillRect(x - r, y - r, r * 2, r * 2);
      };
      ctx.globalCompositeOperation = "screen";
      spot(151, faceH * 0.2, "255,255,255", 0.32);
      spot(1, faceH * 0.07, "255,255,255", 0.28);
      spot(50, faceH * 0.12, "255,255,255", 0.2);
      spot(280, faceH * 0.12, "255,255,255", 0.2);
      spot(152, faceH * 0.09, "255,255,255", 0.14);
      ctx.globalCompositeOperation = "source-over";
      spot(13, faceH * 0.1, "0,0,0", 0.3);
      spot(129, faceH * 0.06, "0,0,0", 0.28);
      spot(358, faceH * 0.06, "0,0,0", 0.28);

      // 5) Web: spokes and sagging rings in the face's own axes. A light edge gives it a raised look.
      const P = (rho, ang) => [
        cx0 + (svx * Math.cos(ang) + uvx * Math.sin(ang)) * rho,
        cy0 + (svy * Math.cos(ang) + uvy * Math.sin(ang)) * rho,
      ];
      const web = new Path2D();
      const kind = patternRef.current;
      // Pattern coordinates (aa, bb) are in half-face units along the face's own axes.
      const Pab = (aa, bb) => [cx0 + svx * aa + uvx * bb, cy0 + svy * aa + uvy * bb];
      if (kind === "web") {
        for (let i = 0; i < WEB_SPOKES; i++) {
          const ang = (i / WEB_SPOKES) * Math.PI * 2;
          const [x1, y1] = P(0.05, ang);
          const [x2, y2] = P(WEB_RINGS[WEB_RINGS.length - 1], ang);
          web.moveTo(x1, y1);
          web.lineTo(x2, y2);
        }
        for (let k = 0; k < WEB_RINGS.length; k++) {
          const rho = WEB_RINGS[k];
          for (let i = 0; i < WEB_SPOKES; i++) {
            const t0 = (i / WEB_SPOKES) * Math.PI * 2;
            const t1 = ((i + 1) / WEB_SPOKES) * Math.PI * 2;
            const [x0, y0] = P(rho, t0);
            const [x1, y1] = P(rho, t1);
            const [qx, qy] = P(rho * 0.86, (t0 + t1) / 2);
            web.moveTo(x0, y0);
            web.quadraticCurveTo(qx, qy, x1, y1);
          }
        }
      } else if (kind === "hex") {
        const r = 0.13;
        const dx = r * 1.5;
        const dy = Math.sqrt(3) * r;
        for (let col = -11; col <= 11; col++) {
          for (let row = -10; row <= 10; row++) {
            const ax = col * dx;
            const by = row * dy + (col & 1 ? dy / 2 : 0);
            for (let v = 0; v <= 6; v++) {
              const ang = (Math.PI / 3) * v;
              const [x, y] = Pab(ax + r * Math.cos(ang), by + r * Math.sin(ang));
              if (v === 0) web.moveTo(x, y);
              else web.lineTo(x, y);
            }
          }
        }
      } else if (kind === "grid") {
        const step = 0.2;
        for (let k = -12; k <= 12; k++) {
          const c = k * step;
          const [x1, y1] = Pab(-2.2, c + 2.2);
          const [x2, y2] = Pab(2.2, c - 2.2);
          web.moveTo(x1, y1);
          web.lineTo(x2, y2);
          const [x3, y3] = Pab(-2.2, -2.2 - c);
          const [x4, y4] = Pab(2.2, 2.2 - c);
          web.moveTo(x3, y3);
          web.lineTo(x4, y4);
        }
      }
      ctx.save();
      ctx.translate(-0.9 * dpr, -0.9 * dpr);
      ctx.strokeStyle = rgb(th.webHi, 0.28 * al);
      ctx.lineWidth = 2.2 * dpr;
      ctx.stroke(web);
      ctx.restore();
      ctx.strokeStyle = rgb(th.web, 0.92 * al);
      ctx.lineWidth = 1.5 * dpr;
      ctx.stroke(web);
      ctx.restore();

      // Dark outline of the mask.
      ctx.strokeStyle = `rgba(8,6,10,${0.7 * al})`;
      ctx.lineWidth = 2 * dpr;
      ctx.stroke(oval);

      // 6) Lenses: angled, pointed shapes bigger than the eyes. Translucent, so your eyes show through.
      const upLen = Math.hypot(uvx, uvy) || 1;
      const vx = uvx / upLen;
      const vy = uvy / upLen;
      [
        [362, 263],
        [133, 33],
      ].forEach(([inner, outer]) => {
        const [ix, iy] = pt(inner);
        const [ox, oy] = pt(outer);
        const ew = Math.hypot(ox - ix, oy - iy) || 1;
        const ex = (ix + ox) / 2;
        const ey = (iy + oy) / 2;
        const L = ew * 1.5;
        const ux = (ox - ix) / ew;
        const uy = (oy - iy) / ew;
        const Q = (aa, bb) => [ex + ux * L * aa + vx * L * bb, ey + uy * L * aa + vy * L * bb];
        const A = Q(-0.52, -0.1);
        const C = Q(0.62, 0.16);
        const T = Q(0.06, 0.55);
        const B = Q(0.08, -0.4);
        const lens = new Path2D();
        lens.moveTo(A[0], A[1]);
        lens.quadraticCurveTo(T[0], T[1], C[0], C[1]);
        lens.quadraticCurveTo(B[0], B[1], A[0], A[1]);
        lens.closePath();

        const lg = ctx.createLinearGradient(T[0], T[1], B[0], B[1]);
        lg.addColorStop(0, rgb(th.lens, 0.62 * al));
        lg.addColorStop(1, rgb(th.lens, 0.3 * al));
        ctx.fillStyle = lg;
        ctx.fill(lens);

        ctx.save();
        ctx.shadowColor = `rgba(0,0,0,${0.6 * al})`;
        ctx.shadowBlur = 9 * dpr;
        ctx.strokeStyle = `rgba(8,6,10,${0.95 * al})`;
        ctx.lineWidth = 2.8 * dpr;
        ctx.stroke(lens);
        ctx.restore();

        // Glossy streak near the upper edge.
        const g0 = Q(-0.3, 0.2);
        const g1 = Q(0.22, 0.27);
        const gc = Q(-0.05, 0.3);
        ctx.beginPath();
        ctx.moveTo(g0[0], g0[1]);
        ctx.quadraticCurveTo(gc[0], gc[1], g1[0], g1[1]);
        ctx.strokeStyle = `rgba(255,255,255,${0.7 * al})`;
        ctx.lineWidth = 2.2 * dpr;
        ctx.lineCap = "round";
        ctx.stroke();
      });
    };

    const drawMesh = (a, cx, cy, R, time) => {
      if (!SHOW_MESH || !S.hasFace || !TESS.length || a < 0.01) return;
      const p = S.pts;
      const portraitMesh = insideRef.current === "portrait";
      const mm = portraitMesh ? 3 : 1;
      const mc = (THEMES[themeRef.current] || THEMES.suit).strand[2];
      const baseCol = portraitMesh ? `${mc[0]},${mc[1]},${mc[2]}` : "255,170,165";
      const hiCol = portraitMesh ? "255,255,255" : "255,205,200";
      const path = new Path2D();
      for (let i = 0; i < TESS.length; i++) {
        const e = TESS[i];
        path.moveTo(p[e.start * 2], p[e.start * 2 + 1]);
        path.lineTo(p[e.end * 2], p[e.end * 2 + 1]);
      }
      ctx.lineWidth = dims.dpr * 0.6;
      ctx.strokeStyle = `rgba(${baseCol},${Math.min(1, 0.1 * a * mm)})`;
      ctx.stroke(path);

      // Scan beam sweeping top to bottom: the mesh glows brighter inside the band.
      const u = (time / 2.6) % 1;
      const bandH = R * 0.26;
      const by = cy - R + u * R * 2;
      ctx.save();
      ctx.beginPath();
      ctx.rect(cx - R, by - bandH / 2, R * 2, bandH);
      ctx.clip();
      ctx.strokeStyle = `rgba(${hiCol},${Math.min(1, 0.55 * a * (portraitMesh ? 1.6 : 1))})`;
      ctx.lineWidth = dims.dpr * 0.8;
      ctx.stroke(path);
      const g = ctx.createLinearGradient(0, by - bandH / 2, 0, by + bandH / 2);
      g.addColorStop(0, "rgba(255,90,90,0)");
      g.addColorStop(0.5, `rgba(255,90,90,${0.2 * a})`);
      g.addColorStop(1, "rgba(255,90,90,0)");
      ctx.fillStyle = g;
      ctx.fillRect(cx - R, by - bandH / 2, R * 2, bandH);
      ctx.restore();
    };

    const drawStrands = (cx, cy, R, time, inside) => {
      const a = S.amount * (1 - S.release);
      if (a < 0.01) return;
      const { pull, spread } = S;
      const K = TOTAL_ANCHORS;
      const limit = S.limit;
      const boost = Math.min(1.8, Math.sqrt(STRAND_COUNT / limit)); // keep the weave as dense when fewer lines are drawn

      // Line portrait: every filament starts from a point attached to your body (face frame) and is
      // only drawn while that point lies inside your silhouette.
      const portrait = insideRef.current === "portrait";
      const cc = cover();
      let fx = cx;
      let fy = cy;
      let fsx = R / 3;
      let fsy = 0;
      let fux = 0;
      let fuy = -R / 3;
      if (S.hasFace) {
        const P0 = S.pts;
        fx = P0[168 * 2];
        fy = P0[168 * 2 + 1];
        fsx = (P0[454 * 2] - P0[234 * 2]) * 0.5;
        fsy = (P0[454 * 2 + 1] - P0[234 * 2 + 1]) * 0.5;
        fux = (P0[10 * 2] - P0[152 * 2]) * 0.5;
        fuy = (P0[10 * 2 + 1] - P0[152 * 2 + 1]) * 0.5;
      }
      const inPerson = (x, y, st) => {
        if (S.segOk) {
          const nx = (dims.W - x - cc.ox) / cc.w;
          const ny = (y - cc.oy) / cc.h;
          if (nx < 0 || nx >= 1 || ny < 0 || ny >= 1) return false;
          return S.seg[Math.floor(ny * GRID_H) * GRID_W + Math.floor(nx * GRID_W)] === 1;
        }
        const e1 = st.fa / 1.1;
        const e2 = (st.fb + 0.2) / 1.4;
        return e1 * e1 + e2 * e2 <= 1; // rough head-and-neck ellipse
      };

      // Without a face, the dots fall back to a cluster in the middle of the circle.
      const anchors = S.hasFace
        ? S.anchors
        : Array.from({ length: K }, (_, i) => {
            const ang = i * 2.399;
            const r = R * 0.35 * Math.sqrt((i + 0.5) / K);
            return { x: cx + Math.cos(ang) * r, y: cy + Math.sin(ang) * r };
          });

      const grow = smooth(clamp(S.amount * 1.25));
      const fly = S.release * R * 1.4;
      ctx.lineCap = "round";

      for (let b = 0; b < BUCKETS; b++) {
        const st = (STYLE_SETS[themeRef.current] || STYLE_SETS.suit)[b];
        ctx.beginPath();
        const list = BUCKET_LISTS[b];
        for (let n = 0; n < list.length; n++) {
          const si = list[n];
          if (si >= limit) continue;
          const s = STRANDS[si];
          let anX;
          let anY;
          if (portrait) {
            anX = fx + fsx * s.fa + fux * s.fb;
            anY = fy + fsy * s.fa + fuy * s.fb;
            if (!inPerson(anX, anY, s)) continue;
          } else {
            const an = anchors[s.anchor];
            anX = an.x;
            anY = an.y;
          }
          // Points near or outside the rim fade out: their lines shrink back into the point.
          const vis = clamp((R - Math.hypot(anX - cx, anY - cy)) / (R * 0.06));
          if (vis < 0.02) continue;
          const dx = Math.cos(s.angle);
          const dy = Math.sin(s.angle);

          // Outer end sits on the circle edge and gets dragged by head motion.
          const ang = s.angle + spread * (s.tone - 0.5) * 0.7;
          let ex = cx + Math.cos(ang) * R + pull.x * (0.5 + s.tone * 0.9);
          let ey = cy + Math.sin(ang) * R + pull.y * (0.5 + s.tone * 0.9);
          if (inside) {
            // Always project the outer end onto the rim, so every line touches the circle edge.
            const ddx = ex - cx;
            const ddy = ey - cy;
            const d = Math.hypot(ddx, ddy) || 1;
            ex = cx + (ddx / d) * R;
            ey = cy + (ddy / d) * R;
          }

          const x1 = anX + dx * fly * 0.6;
          const y1 = anY + dy * fly * 0.6;
          const x2 = x1 + (ex - x1) * grow * vis + dx * fly;
          const y2 = y1 + (ey - y1) * grow * vis + dy * fly;

          const len = Math.hypot(x2 - x1, y2 - y1) || 1;
          const bend = (s.bend + Math.sin(time * 0.9 + s.phase) * 0.03) * (1 + spread * 1.5) * R * 0.3;
          const qx = (x1 + x2) / 2 - ((y2 - y1) / len) * bend;
          const qy = (y1 + y2) / 2 + ((x2 - x1) / len) * bend;

          ctx.moveTo(x1, y1);
          ctx.quadraticCurveTo(qx, qy, x2, y2);
        }
        ctx.strokeStyle = `rgba(${st.r},${st.g},${st.b},${Math.min(1, st.alpha * a * boost)})`;
        ctx.lineWidth = st.width * dims.dpr * 0.85;
        ctx.stroke();
      }
    };

    const drawHands = () => {
      if (!showHandsRef.current) return;
      const dpr = dims.dpr;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      for (let h = 0; h < S.handCount; h++) {
        if (!S.handReady[h]) continue;
        const p = S.hpts[h];
        const bones = new Path2D();
        for (let i = 0; i < HAND_BONES.length; i++) {
          const [a, b] = HAND_BONES[i];
          bones.moveTo(p[a * 2], p[a * 2 + 1]);
          bones.lineTo(p[b * 2], p[b * 2 + 1]);
        }
        // Soft glow, then the bright bone lines.
        ctx.strokeStyle = "rgba(255,50,75,0.28)";
        ctx.lineWidth = 7 * dpr;
        ctx.stroke(bones);
        ctx.strokeStyle = "rgba(255,160,160,0.95)";
        ctx.lineWidth = 2 * dpr;
        ctx.stroke(bones);
        // Joint markers (red, fingertips a little larger).
        for (let i = 0; i < 21; i++) {
          const tip = FINGERTIPS.includes(i);
          ctx.beginPath();
          ctx.arc(p[i * 2], p[i * 2 + 1], (tip ? 4.6 : 3.4) * dpr, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(205,28,48,0.95)";
          ctx.fill();
          ctx.strokeStyle = "rgba(255,190,190,0.9)";
          ctx.lineWidth = 1.2 * dpr;
          ctx.stroke();
        }
      }
    };

    const render = (time) => {
      const { W, H } = dims;
      ctx.clearRect(0, 0, W, H);
      drawVideo();
      if (S.open <= 0.001) {
        drawHands();
        return;
      }

      const baseR = S.R;
      const R = baseR * smooth(S.open);
      const a = S.amount * (1 - S.release);

      // Slightly dim everything outside the circle.
      ctx.fillStyle = "rgba(0,0,0,0.3)";
      ctx.fillRect(0, 0, W, H);

      ctx.save();
      ctx.beginPath();
      ctx.arc(S.cx, S.cy, R, 0, Math.PI * 2);
      ctx.clip();
      const portrait = insideRef.current === "portrait";
      if (portrait) {
        ctx.fillStyle = "rgb(7,4,9)";
        ctx.fillRect(S.cx - R, S.cy - R, R * 2, R * 2);
        const cm = camMixRef.current;
        if (cm > 0.01) {
          ctx.globalAlpha = cm;
          drawVideo();
          ctx.globalAlpha = 1;
        }
      } else {
        drawVideo(); // un-dimmed, un-zoomed video inside the circle
      }

      // Pale blank disc at the start, fading away as the filaments ignite.
      const pale = S.phase === "opening" ? 0.88 * smooth(S.open) * (1 - clamp(S.amount * 2.2)) : 0;
      if (pale > 0.01) {
        ctx.fillStyle = `rgba(242,235,229,${pale})`;
        ctx.fillRect(S.cx - R, S.cy - R, R * 2, R * 2);
      }

      // Red wash: clear in the middle so the face reads, denser at the rim.
      if (a > 0.01) {
        const g = ctx.createRadialGradient(S.cx, S.cy, R * 0.15, S.cx, S.cy, R);
        const wc = (THEMES[themeRef.current] || THEMES.suit).side;
        g.addColorStop(0, `rgba(${wc[0]},${wc[1]},${wc[2]},${0.03 * a})`);
        g.addColorStop(1, `rgba(${wc[0]},${wc[1]},${wc[2]},${0.2 * a})`);
        ctx.fillStyle = g;
        ctx.fillRect(S.cx - R, S.cy - R, R * 2, R * 2);
      }

      if (portrait) drawPortrait(a, S.cx, S.cy, R, time);
      else drawMask(a);
      drawMesh(a, S.cx, S.cy, R, time);
      if (S.release < 0.02) drawStrands(S.cx, S.cy, R, time, true);

      // White ignition flash while the filaments appear.
      const flare = S.phase === "opening" ? Math.sin(clamp(S.amount / 0.55) * Math.PI) : 0;
      if (flare > 0.01) {
        ctx.globalCompositeOperation = "lighter";
        const f = ctx.createRadialGradient(S.cx, S.cy, 0, S.cx, S.cy, R * 0.8);
        f.addColorStop(0, `rgba(255,255,255,${0.75 * flare})`);
        f.addColorStop(0.4, `rgba(255,190,180,${0.35 * flare})`);
        f.addColorStop(1, "rgba(255,70,60,0)");
        ctx.fillStyle = f;
        ctx.fillRect(S.cx - R, S.cy - R, R * 2, R * 2);
        ctx.globalCompositeOperation = "source-over";
      }
      ctx.restore();

      // When released, the filaments fly out past the edge.
      if (S.release >= 0.02) drawStrands(S.cx, S.cy, baseR, time, false);

      // Thin pale ring.
      ctx.beginPath();
      ctx.arc(S.cx, S.cy, R, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(240,230,226,0.9)";
      ctx.lineWidth = Math.max(1, dims.dpr * 1.2);
      ctx.stroke();

      drawHands();
    };

    // --------------------------------------------------------------- tracking
    const processHand = (res) => {
      const list = res.landmarks || [];
      const count = Math.min(MAX_HANDS, list.length);
      const c = cover();
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      let anyOpen = false;
      let anyFist = false;
      let anyPeace = false;
      for (let h = 0; h < count; h++) {
        const lm = list[h];
        const d = (p, q) => Math.hypot((p.x - q.x) * vw, (p.y - q.y) * vh);
        // A finger counts as extended when its tip is farther from the wrist than its middle joint.
        const ext = [
          [8, 6],
          [12, 10],
          [16, 14],
          [20, 18],
        ].map(([tip, pip]) => d(lm[0], lm[tip]) > d(lm[0], lm[pip]) * 1.15);
        const extended = ext.filter(Boolean).length;
        if (extended >= 4) anyOpen = true;
        if (extended <= 1) anyFist = true;
        if (ext[0] && ext[1] && !ext[2] && !ext[3]) anyPeace = true; // index + middle only
        for (let i = 0; i < 21; i++) {
          S.rawHands[h][i * 2] = dims.W - (c.ox + lm[i].x * c.w);
          S.rawHands[h][i * 2 + 1] = c.oy + lm[i].y * c.h;
        }
      }
      for (let h = count; h < MAX_HANDS; h++) S.handReady[h] = false;
      S.handCount = count;
      S.hasHand = count > 0;
      S.anyOpen = anyOpen;
      S.anyFist = anyFist;
      S.anyPeace = anyPeace;
    };

    const processSeg = (res) => {
      const m = res.categoryMask;
      if (!m) return;
      const arr = m.getAsUint8Array();
      const mw = m.width;
      const mh = m.height;
      // Which mask value means "person"? Read it at the face position when a face is visible.
      if (S.hasFace) {
        const fx = clamp(Math.floor(S.faceNX * mw), 0, mw - 1);
        const fy = clamp(Math.floor(S.faceNY * mh), 0, mh - 1);
        S.personVal = arr[fy * mw + fx];
      }
      const pv = S.personVal;
      for (let gy = 0; gy < GRID_H; gy++) {
        const sy = Math.min(mh - 1, Math.floor(((gy + 0.5) * mh) / GRID_H));
        for (let gx = 0; gx < GRID_W; gx++) {
          const sx = Math.min(mw - 1, Math.floor(((gx + 0.5) * mw) / GRID_W));
          const isPerson = arr[sy * mw + sx] === pv ? 1 : 0;
          const i = gy * GRID_W + gx;
          S.seg[i] = isPerson;
          const o = i * 4;
          segImg.data[o] = 255;
          segImg.data[o + 1] = 255;
          segImg.data[o + 2] = 255;
          segImg.data[o + 3] = isPerson ? 255 : 0;
        }
      }
      segCtx.putImageData(segImg, 0, 0);
      S.segOk = true;
    };

    const processFace = (res) => {
      const lm = res.faceLandmarks && res.faceLandmarks[0];
      if (!lm) {
        S.hasFace = false;
        return;
      }
      const c = cover();
      let minX = 1;
      let maxX = 0;
      let minY = 1;
      let maxY = 0;
      const n = Math.min(lm.length, LANDMARK_COUNT);
      for (let i = 0; i < n; i++) {
        const q = lm[i];
        S.rawPts[i * 2] = dims.W - (c.ox + q.x * c.w);
        S.rawPts[i * 2 + 1] = c.oy + q.y * c.h;
        if (q.x < minX) minX = q.x;
        if (q.x > maxX) maxX = q.x;
        if (q.y < minY) minY = q.y;
        if (q.y > maxY) maxY = q.y;
      }
      S.faceNX = (minX + maxX) / 2;
      S.faceNY = (minY + maxY) / 2;
      S.fcx = dims.W - (c.ox + ((minX + maxX) / 2) * c.w);
      S.fcy = c.oy + ((minY + maxY) / 2) * c.h;
      S.fcr = (Math.max((maxX - minX) * c.w, (maxY - minY) * c.h) / 2) * FACE_SCALE * 1.15;
      if (!S.hasFace) {
        S.pts.set(S.rawPts);
        S.lagX = S.fcx;
        S.lagY = S.fcy;
      }
      S.hasFace = true;
    };

    // ------------------------------------------------------------------- logic
    const step = (dt) => {
      const minDim = Math.min(dims.W, dims.H);
      const pdt = dt * speedRef.current;

      // Smooth the hand skeletons.
      for (let h = 0; h < S.handCount; h++) {
        if (!S.handReady[h]) {
          S.hpts[h].set(S.rawHands[h]);
          S.handReady[h] = true;
        } else {
          const hk = 1 - Math.exp(-dt * 30);
          for (let i = 0; i < 42; i++) S.hpts[h][i] = lerp(S.hpts[h][i], S.rawHands[h][i], hk);
        }
      }

      // Smooth the landmarks and refresh the dot positions.
      if (S.hasFace) {
        const k = 1 - Math.exp(-dt * 26);
        for (let i = 0; i < S.pts.length; i++) S.pts[i] = lerp(S.pts[i], S.rawPts[i], k);
        for (let i = 0; i < ANCHOR_IDX.length; i++) {
          const idx = ANCHOR_IDX[i];
          S.anchors[i].x = S.pts[idx * 2];
          S.anchors[i].y = S.pts[idx * 2 + 1];
        }
        const P = S.pts;
        const chinX = P[152 * 2];
        const chinY = P[152 * 2 + 1];
        const upX = P[10 * 2] - chinX; // chin -> forehead
        const upY = P[10 * 2 + 1] - chinY;
        const sideX = P[454 * 2] - P[234 * 2]; // across the face
        const sideY = P[454 * 2 + 1] - P[234 * 2 + 1];
        for (let i = 0; i < NECK_DEFS.length; i++) {
          const [f, g] = NECK_DEFS[i];
          const an = S.anchors[ANCHOR_IDX.length + i];
          an.x = chinX - upX * f + sideX * g;
          an.y = chinY - upY * f + sideY * g;
        }
      }

      // The circle is pinned to the middle of the screen and does not follow the head.
      S.cx = dims.W / 2;
      S.cy = dims.H / 2;
      const target = minDim * 0.44 * sizeRef.current;
      S.R = S.R ? lerp(S.R, target, 1 - Math.exp(-dt * 8)) : target;

      // Movement pulls the outer ends of the lines along with you (until you leave the circle).
      let velX = 0;
      let velY = 0;
      if (S.hasFace) {
        const lk = 1 - Math.exp(-dt * 3);
        S.lagX = lerp(S.lagX, S.fcx, lk);
        S.lagY = lerp(S.lagY, S.fcy, lk);
        velX = S.fcx - S.lagX;
        velY = S.fcy - S.lagY;
      }
      let px = S.hasFace ? (S.fcx - S.cx) * 0.35 + velX * 1.2 : 0;
      let py = S.hasFace ? (S.fcy - S.cy) * 0.35 + velY * 1.2 : 0;
      const pm = Math.hypot(px, py);
      const pmax = S.R * 0.5;
      if (pm > pmax) {
        px *= pmax / pm;
        py *= pmax / pm;
      }
      const pk = 1 - Math.exp(-dt * 12);
      S.pull.x = lerp(S.pull.x, px, pk);
      S.pull.y = lerp(S.pull.y, py, pk);
      S.spread = lerp(S.spread, clamp(Math.hypot(velX, velY) / (S.R * 0.25)), pk);

      // Gesture timers (time based, so they behave the same at any frame rate).
      const useG = gestureRef.current;
      if (!S.anyOpen) S.armed = true;
      S.palmT = S.anyOpen ? S.palmT + dt : 0;
      S.fistT = S.anyFist ? S.fistT + dt : 0;
      S.peaceT = S.anyPeace ? S.peaceT + dt : 0;
      if (!S.anyPeace) S.peaceArmed = true;
      if (useG && S.peaceArmed && S.peaceT >= 0.4) {
        // Peace sign: switch to the next color style.
        S.peaceArmed = false;
        const keys = Object.keys(THEMES);
        const next = keys[(keys.indexOf(themeRef.current) + 1) % keys.length];
        themeRef.current = next;
        setTheme(next);
        showToast(`Style: ${THEMES[next].label}`);
      }

      // Commands from the buttons and the space bar.
      let cmd = cmdRef.current;
      cmdRef.current = null;
      if (cmd === "toggle") cmd = S.phase === "idle" ? "start" : "stop";

      const begin = () => {
        if (!S.hasFace) {
          S.cx = dims.W / 2;
          S.cy = dims.H / 2;
        }
        S.open = 0;
        S.amount = 0;
        S.release = 0;
        S.phase = "opening";
        S.palmT = 0;
        S.fistT = 0;
      };

      if (cmd === "start" && S.phase === "idle") begin();
      if (cmd === "stop" && (S.phase === "opening" || S.phase === "active")) S.phase = "releasing";

      if (S.phase === "idle" && useG && S.armed && S.palmT >= HOLD_TIME) {
        S.armed = false;
        begin();
      }
      if ((S.phase === "opening" || S.phase === "active") && useG && S.fistT >= HOLD_TIME) {
        S.phase = "releasing";
      }

      switch (S.phase) {
        case "opening":
          S.open = clamp(S.open + pdt / 0.9);
          if (S.open > 0.6) S.amount = clamp(S.amount + pdt / 1.3);
          if (S.open >= 1 && S.amount >= 1) S.phase = "active";
          break;
        case "releasing":
          S.release = clamp(S.release + pdt / 1.5);
          if (S.release >= 1) {
            S.phase = "empty";
            S.emptyT = 0;
            S.amount = 0;
          }
          break;
        case "empty":
          S.emptyT += pdt;
          if (S.emptyT > 0.6) S.phase = "closing";
          break;
        case "closing":
          S.open = clamp(S.open - pdt / 0.9);
          if (S.open <= 0) {
            S.phase = "idle";
            S.release = 0;
            S.armed = false;
          }
          break;
        default:
      }

      // Quality: a fixed level, or automatic (drop to fewer lines when the frame rate is low).
      const qSel = qualityRef.current;
      if (qSel !== "auto") {
        S.limit = QUALITY_LEVELS[Number(qSel)];
      } else {
        if (S.phase === "idle") {
          S.lowT = 0;
        } else {
          S.fpsEma = lerp(S.fpsEma, 1 / Math.max(dt, 0.001), 0.05);
          S.cool = Math.max(0, S.cool - dt);
          if (S.fpsEma < 38 && S.cool === 0) S.lowT += dt;
          else S.lowT = 0;
          if (S.lowT > 1.5 && S.level < QUALITY_LEVELS.length - 1) {
            S.level++;
            S.lowT = 0;
            S.cool = 3;
          }
        }
        S.limit = QUALITY_LEVELS[S.level];
      }

      const handState = S.anyFist ? "fist" : S.anyOpen ? "open" : "none";
      const key = `${S.phase}|${handState}|${S.handCount}|${S.hasFace}|${S.limit}|${S.segOk}`;
      setHud((h) =>
        h.key === key ? h : { key, phase: S.phase, palm: handState, hands: S.handCount, face: S.hasFace, lines: S.limit, seg: S.segOk }
      );
    };

    // ------------------------------------------------------------------- setup
    (async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
        if (cancelled) return;
        video.srcObject = stream;
        await video.play();

        const fileset = await FilesetResolver.forVisionTasks(WASM);
        hand = await createTask(HandLandmarker, fileset, HAND_MODEL, { numHands: MAX_HANDS });
        face = await createTask(FaceLandmarker, fileset, FACE_MODEL, { numFaces: 1 });
        try {
          segmenter = await createTask(ImageSegmenter, fileset, SEG_MODEL, {
            outputCategoryMask: true,
            outputConfidenceMasks: false,
          });
        } catch (e) {
          segmenter = null; // the effect still works, using the face outline instead of the full body
        }
        if (cancelled) return;

        resize();
        ro = new ResizeObserver(resize);
        ro.observe(canvas);
        setStatus("ready");

        let last = performance.now();
        let lastVideoTime = -1;
        let frame = 0;
        const loop = (now) => {
          const dt = Math.min(0.05, (now - last) / 1000);
          last = now;
          if (video.readyState >= 2) {
            if (video.currentTime !== lastVideoTime) {
              lastVideoTime = video.currentTime;
              frame++;
              processFace(face.detectForVideo(video, performance.now()));
              if (frame % 2 === 0) processHand(hand.detectForVideo(video, performance.now()));
              if (segmenter && frame % 2 === 1) {
                try {
                  segmenter.segmentForVideo(video, performance.now(), processSeg);
                } catch (e) {
                  S.segOk = false;
                }
              }
            }
            step(dt);
            render(now / 1000);
          }
          raf = requestAnimationFrame(loop);
        };
        raf = requestAnimationFrame(loop);
      } catch (e) {
        if (!cancelled) {
          setError(e && e.message ? e.message : String(e));
          setStatus("error");
        }
      }
    })();

    return () => {
      cancelled = true;
      cancelAnimationFrame(raf);
      clearTimeout(toastTimer);
      if (ro) ro.disconnect();
      if (stream) stream.getTracks().forEach((t) => t.stop());
      if (hand) hand.close();
      if (face) face.close();
      if (segmenter) segmenter.close();
    };
  }, [started]);

  const running = hud.phase === "opening" || hud.phase === "active";
  const handLabel = hud.palm === "open" ? "open palm" : hud.palm === "fist" ? "fist" : "no gesture";
  const hint =
    hud.phase === "idle"
      ? hud.face
        ? "Raise an open palm to start"
        : "Show your face to the camera"
      : running
      ? "Make a fist to close it"
      : "";

  return (
    <div
      style={{
        position: "relative",
        width: "100%",
        height: "100vh",
        background: "#070607",
        overflow: "hidden",
        fontFamily: "system-ui, sans-serif",
      }}
    >
      <video
        ref={videoRef}
        playsInline
        muted
        style={{ position: "absolute", width: 160, height: 90, opacity: 0.01, zIndex: -1, pointerEvents: "none" }}
      />
      <canvas ref={canvasRef} style={{ position: "absolute", inset: 0, width: "100%", height: "100%", display: "block" }} />

      {status === "idle" && (
        <div style={{ position: "absolute", inset: 0, display: "grid", placeItems: "center" }}>
          <button
            onClick={() => {
              setStatus("loading");
              setStarted(true);
            }}
            style={{ ...buttonStyle, padding: "12px 24px", fontSize: 16 }}
          >
            Start camera
          </button>
        </div>
      )}
      {status === "loading" && (
        <div style={{ position: "absolute", inset: 0, display: "grid", placeItems: "center", color: "#e9dfdc" }}>
          Loading camera and tracking models...
        </div>
      )}
      {status === "error" && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            display: "grid",
            placeItems: "center",
            color: "#f1b8b8",
            padding: 24,
            textAlign: "center",
          }}
        >
          Could not start the camera: {error}
        </div>
      )}

      {status === "ready" && (
        <>
          <div
            style={{
              position: "absolute",
              top: 16,
              right: 16,
              zIndex: 20,
              display: "flex",
              alignItems: "center",
              gap: 12,
              padding: "8px 12px",
              background: "rgba(10,6,7,0.74)",
              border: "1px solid #3a1a20",
              borderRadius: 8,
              color: "#f1e4e1",
              fontSize: 14,
            }}
          >
            <button
              onClick={recording ? stopRecording : startRecording}
              style={{ ...buttonStyle, borderColor: recording ? "#ff4d5e" : "#7a2a34", display: "flex", alignItems: "center", gap: 8 }}
            >
              <span
                style={{
                  width: 10,
                  height: 10,
                  borderRadius: recording ? 2 : 5,
                  background: "#ff3b4e",
                  display: "inline-block",
                }}
              />
              {recording
                ? `Stop recording ${String(Math.floor(recSeconds / 60)).padStart(2, "0")}:${String(recSeconds % 60).padStart(2, "0")}`
                : "Record"}
            </button>
            <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <input type="checkbox" checked={withMic} disabled={recording} onChange={(e) => setWithMic(e.target.checked)} />
              Mic
            </label>
            {clip && !recording && (
              <a href={clip.url} download={clip.name} style={{ color: "#ffb3ba" }}>
                Download last recording
              </a>
            )}
            {recError && <span style={{ color: "#ff9aa5" }}>{recError}</span>}
          </div>
          {toast && (
            <div
              style={{
                position: "absolute",
                top: 64,
                left: 0,
                right: 0,
                textAlign: "center",
                color: "#fff",
                textShadow: "0 1px 10px #000",
                fontSize: 20,
                fontWeight: 600,
                pointerEvents: "none",
              }}
            >
              {toast}
            </div>
          )}
          {hint && (
            <div
              style={{
                position: "absolute",
                top: 20,
                left: 0,
                right: 0,
                textAlign: "center",
                color: "#f6e9e6",
                textShadow: "0 1px 8px #000",
                fontSize: 16,
                pointerEvents: "none",
              }}
            >
              {hint}
            </div>
          )}
          <div
            style={{
              position: "absolute",
              left: "50%",
              bottom: 20,
              zIndex: 20,
              transform: "translateX(-50%)",
              width: "max-content",
              maxWidth: "94vw",
              display: "flex",
              flexWrap: "wrap",
              alignItems: "center",
              justifyContent: "center",
              gap: 14,
              padding: "10px 16px",
              background: "rgba(10,6,7,0.74)",
              border: "1px solid #3a1a20",
              borderRadius: 8,
              color: "#f1e4e1",
              fontSize: 14,
            }}
          >
            <button
              onClick={() => (cmdRef.current = "start")}
              disabled={hud.phase !== "idle"}
              style={{ ...buttonStyle, opacity: hud.phase !== "idle" ? 0.4 : 1 }}
            >
              Start
            </button>
            <button
              onClick={() => (cmdRef.current = "stop")}
              disabled={!running}
              style={{ ...buttonStyle, opacity: running ? 1 : 0.4 }}
            >
              Stop
            </button>
            <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
              Speed
              <input
                type="range"
                min={0.25}
                max={2}
                step={0.05}
                value={speed}
                onChange={(e) => setSpeed(parseFloat(e.target.value))}
                style={{ accentColor: "#b3202f", width: 100 }}
              />
              {speed.toFixed(2)}x
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
              Size
              <input
                type="range"
                min={0.5}
                max={1.6}
                step={0.05}
                value={size}
                onChange={(e) => setSize(parseFloat(e.target.value))}
                style={{ accentColor: "#b3202f", width: 100 }}
              />
              {size.toFixed(2)}x
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
              Mask
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={mask}
                onChange={(e) => setMask(parseFloat(e.target.value))}
                style={{ accentColor: "#b3202f", width: 100 }}
              />
              {Math.round(mask * 100)}%
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
              Style
              <select
                value={theme}
                onChange={(e) => setTheme(e.target.value)}
                style={{ background: "#2a1418", color: "#f1dcd8", border: "1px solid #7a2a34", borderRadius: 6, padding: "5px 8px" }}
              >
                {Object.entries(THEMES).map(([k, t]) => (
                  <option key={k} value={k}>
                    {t.label}
                  </option>
                ))}
              </select>
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
              Inside circle
              <select value={inside} onChange={(e) => setInside(e.target.value)} style={selectStyle}>
                <option value="portrait">Line portrait (lines only)</option>
                <option value="camera">Camera with mask</option>
              </select>
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6, opacity: inside === "portrait" ? 1 : 0.4 }}>
              Camera
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={camMix}
                disabled={inside !== "portrait"}
                onChange={(e) => setCamMix(parseFloat(e.target.value))}
                style={{ accentColor: "#b3202f", width: 90 }}
              />
              {Math.round(camMix * 100)}%
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
              Coverage
              <select value={coverage} onChange={(e) => setCoverage(e.target.value)} style={selectStyle}>
                {COVERAGE_OPTIONS.map(([k, label]) => (
                  <option key={k} value={k}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
              Pattern
              <select value={pattern} onChange={(e) => setPattern(e.target.value)} style={selectStyle}>
                {PATTERN_OPTIONS.map(([k, label]) => (
                  <option key={k} value={k}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
              Quality
              <select value={quality} onChange={(e) => setQuality(e.target.value)} style={selectStyle}>
                {QUALITY_OPTIONS.map(([k, label]) => (
                  <option key={k} value={k}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <input type="checkbox" checked={gestures} onChange={(e) => setGestures(e.target.checked)} />
              Hand gestures
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <input type="checkbox" checked={showHands} onChange={(e) => setShowHands(e.target.checked)} />
              Hand skeleton
            </label>
            <span style={{ opacity: 0.65 }}>
              Hands: {hud.hands} ({handLabel}) | Face: {hud.face ? "found" : "not found"} | Lines: {hud.lines} | Body: {hud.seg ? "tracked" : "not yet"} | Space = start / stop | Peace sign = next style
            </span>
          </div>
        </>
      )}
    </div>
  );
}
