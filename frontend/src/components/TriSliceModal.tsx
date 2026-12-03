import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { api, SliceAxisSummary, TriSliceResponse } from "../api";
import { loadGeometry } from "../three/scene";

interface Props {
  caseId: string;
  fdis: number[];
  generatedFiles: Record<number, { file: string; prepFile?: string }>;
  originalFiles: Record<number, string>;
  antagonistFile?: string;
  version?: string;
  onClose: () => void;
}

const AXIS_META: { key: "x" | "y" | "z"; idx: 0 | 1 | 2; title: string; plane: string; hint: string }[] = [
  { key: "x", idx: 0, title: "X 轴剖面", plane: "YZ 平面", hint: "看牙尖高度、边缘嵴、邻接轮廓" },
  { key: "y", idx: 1, title: "Y 轴剖面", plane: "XZ 平面", hint: "看颊舌尖高度、外形高点、穿龈轮廓" },
  { key: "z", idx: 2, title: "Z 轴剖面", plane: "XY 平面", hint: "看轴面凸度、外展隙与邻接接触区" },
];

/** 预提取三角形顶点和三轴包围区间，保证浏览器端实时切片 < 0.5 ms/层（60 FPS 跟手）。 */
interface FastMesh {
  tris: Float32Array; // F * 9 (ax,ay,az, bx,by,bz, cx,cy,cz)
  nTris: number;
  minX: Float32Array;
  maxX: Float32Array;
  minY: Float32Array;
  maxY: Float32Array;
  minZ: Float32Array;
  maxZ: Float32Array;
  bmin: [number, number, number];
  bmax: [number, number, number];
}

function buildFastMesh(geom: THREE.BufferGeometry): FastMesh {
  const pos = geom.getAttribute("position");
  const idx = geom.index;
  const nTris = idx ? Math.floor(idx.count / 3) : Math.floor(pos.count / 3);
  const tris = new Float32Array(nTris * 9);
  const minX = new Float32Array(nTris);
  const maxX = new Float32Array(nTris);
  const minY = new Float32Array(nTris);
  const maxY = new Float32Array(nTris);
  const minZ = new Float32Array(nTris);
  const maxZ = new Float32Array(nTris);
  let gx0 = Infinity, gy0 = Infinity, gz0 = Infinity;
  let gx1 = -Infinity, gy1 = -Infinity, gz1 = -Infinity;

  for (let t = 0; t < nTris; t++) {
    const i0 = idx ? idx.getX(t * 3) : t * 3;
    const i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
    const i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
    const ax = pos.getX(i0), ay = pos.getY(i0), az = pos.getZ(i0);
    const bx = pos.getX(i1), by = pos.getY(i1), bz = pos.getZ(i1);
    const cx = pos.getX(i2), cy = pos.getY(i2), cz = pos.getZ(i2);
    const o = t * 9;
    tris[o] = ax; tris[o + 1] = ay; tris[o + 2] = az;
    tris[o + 3] = bx; tris[o + 4] = by; tris[o + 5] = bz;
    tris[o + 6] = cx; tris[o + 7] = cy; tris[o + 8] = cz;

    const x0 = Math.min(ax, bx, cx), x1 = Math.max(ax, bx, cx);
    const y0 = Math.min(ay, by, cy), y1 = Math.max(ay, by, cy);
    const z0 = Math.min(az, bz, cz), z1 = Math.max(az, bz, cz);
    minX[t] = x0; maxX[t] = x1;
    minY[t] = y0; maxY[t] = y1;
    minZ[t] = z0; maxZ[t] = z1;
    if (x0 < gx0) gx0 = x0; if (x1 > gx1) gx1 = x1;
    if (y0 < gy0) gy0 = y0; if (y1 > gy1) gy1 = y1;
    if (z0 < gz0) gz0 = z0; if (z1 > gz1) gz1 = z1;
  }
  return { tris, nTris, minX, maxX, minY, maxY, minZ, maxZ, bmin: [gx0, gy0, gz0], bmax: [gx1, gy1, gz1] };
}

/** 纯前端实时正交平面求交：返回扁平线段数组 [u1, v1, u2, v2, ...]。 */
function sliceFastMesh(mesh: FastMesh | null, axIdx: 0 | 1 | 2, coord: number, clipBox?: [number, number, number, number]): Float32Array {
  if (!mesh || mesh.nTris === 0) return new Float32Array(0);
  if (coord < mesh.bmin[axIdx] - 1e-4 || coord > mesh.bmax[axIdx] + 1e-4) return new Float32Array(0);
  const loArr = axIdx === 0 ? mesh.minX : axIdx === 1 ? mesh.minY : mesh.minZ;
  const hiArr = axIdx === 0 ? mesh.maxX : axIdx === 1 ? mesh.maxY : mesh.maxZ;
  const uIdx = axIdx === 0 ? 1 : 0;
  const vIdx = axIdx === 2 ? 1 : 2;
  const tris = mesh.tris;
  const out: number[] = [];

  for (let t = 0; t < mesh.nTris; t++) {
    if (coord < loArr[t] || coord > hiArr[t]) continue;
    const o = t * 9;
    let d0 = tris[o + axIdx] - coord;
    let d1 = tris[o + 3 + axIdx] - coord;
    let d2 = tris[o + 6 + axIdx] - coord;
    if (d0 === 0) d0 = 1e-7;
    if (d1 === 0) d1 = 1e-7;
    if (d2 === 0) d2 = 1e-7;
    const p0 = d0 > 0, p1 = d1 > 0, p2 = d2 > 0;
    const npos = (p0 ? 1 : 0) + (p1 ? 1 : 0) + (p2 ? 1 : 0);
    if (npos === 0 || npos === 3) continue;

    // 找出与另两点异号的孤立顶点
    let ia = 0, ib = 3, ic = 6;
    let da = d0, db = d1, dc = d2;
    const lonePos = npos === 1;
    if (p1 === lonePos) {
      ia = 3; ib = 6; ic = 0; da = d1; db = d2; dc = d0;
    } else if (p2 === lonePos) {
      ia = 6; ib = 0; ic = 3; da = d2; db = d0; dc = d1;
    }
    const tab = da / (da - db);
    const tac = da / (da - dc);
    const u1 = tris[o + ia + uIdx] + tab * (tris[o + ib + uIdx] - tris[o + ia + uIdx]);
    const v1 = tris[o + ia + vIdx] + tab * (tris[o + ib + vIdx] - tris[o + ia + vIdx]);
    const u2 = tris[o + ia + uIdx] + tac * (tris[o + ic + uIdx] - tris[o + ia + uIdx]);
    const v2 = tris[o + ia + vIdx] + tac * (tris[o + ic + vIdx] - tris[o + ia + vIdx]);
    if (clipBox) {
      const mu = 0.5 * (u1 + u2);
      const mv = 0.5 * (v1 + v2);
      if (mu < clipBox[0] || mu > clipBox[1] || mv < clipBox[2] || mv > clipBox[3]) continue;
    }
    out.push(u1, v1, u2, v2);
  }
  return Float32Array.from(out);
}

/** 轻量级前端 2D 轮廓误差计算（< 0.5 ms/层），拖动滑块时实时刷新当前层误差与峰高差。 */
function computeLocalSliceMetrics(pred: Float32Array, gt: Float32Array, axIdx: 0 | 1 | 2) {
  const np = pred.length >> 2;
  const ng = gt.length >> 2;
  if (np === 0 || ng === 0) return null;
  const strideP = Math.max(1, Math.floor(np / 220));
  const strideG = Math.max(1, Math.floor(ng / 220));
  const pPts: number[] = [];
  const gPts: number[] = [];
  let pTop = -Infinity;
  let gTop = -Infinity;
  for (let i = 0; i < np; i += strideP) {
    const o = i * 4;
    const mu = 0.5 * (pred[o] + pred[o + 2]);
    const mv = 0.5 * (pred[o + 1] + pred[o + 3]);
    pPts.push(mu, mv);
    if (pred[o + 1] > pTop) pTop = pred[o + 1];
    if (pred[o + 3] > pTop) pTop = pred[o + 3];
  }
  for (let i = 0; i < ng; i += strideG) {
    const o = i * 4;
    const mu = 0.5 * (gt[o] + gt[o + 2]);
    const mv = 0.5 * (gt[o + 1] + gt[o + 3]);
    gPts.push(mu, mv);
    if (gt[o + 1] > gTop) gTop = gt[o + 1];
    if (gt[o + 3] > gTop) gTop = gt[o + 3];
  }
  const nP = pPts.length >> 1;
  const nG = gPts.length >> 1;
  let sum = 0;
  let mx = 0;
  for (let i = 0; i < nP; i++) {
    const ux = pPts[i * 2], vy = pPts[i * 2 + 1];
    let best = Infinity;
    for (let j = 0; j < nG; j++) {
      const dx = ux - gPts[j * 2], dy = vy - gPts[j * 2 + 1];
      const d2 = dx * dx + dy * dy;
      if (d2 < best) best = d2;
    }
    const d = Math.sqrt(best);
    sum += d;
    if (d > mx) mx = d;
  }
  for (let j = 0; j < nG; j++) {
    const ux = gPts[j * 2], vy = gPts[j * 2 + 1];
    let best = Infinity;
    for (let i = 0; i < nP; i++) {
      const dx = ux - pPts[i * 2], dy = vy - pPts[i * 2 + 1];
      const d2 = dx * dx + dy * dy;
      if (d2 < best) best = d2;
    }
    const d = Math.sqrt(best);
    sum += d;
    if (d > mx) mx = d;
  }
  return {
    mean_mm: sum / (nP + nG),
    max_mm: mx,
    top_diff_mm: axIdx < 2 ? pTop - gTop : null,
  };
}

interface LayerVis {
  pred: boolean;
  gt: boolean;
  prep: boolean;
  ant: boolean;
}

/** 用 0.25 mm 网格哈希快速拆分线段：距离 ref <= tolMm 的判为“重合”（亮绿），其余判为“独有/偏离”。 */
function splitOverlap(segs: Float32Array, ref: Float32Array, tolMm = 0.15): { match: Float32Array; diff: Float32Array } {
  if (!segs.length || !ref.length) return { match: new Float32Array(0), diff: segs };
  const cell = 0.25;
  const inv = 1 / cell;
  const grid = new Map<string, number[]>();
  for (let i = 0; i < ref.length; i += 4) {
    const mu = 0.5 * (ref[i] + ref[i + 2]);
    const mv = 0.5 * (ref[i + 1] + ref[i + 3]);
    const key = `${Math.floor(mu * inv)},${Math.floor(mv * inv)}`;
    let arr = grid.get(key);
    if (!arr) {
      arr = [];
      grid.set(key, arr);
    }
    arr.push(mu, mv);
  }
  const tol2 = tolMm * tolMm;
  const match: number[] = [];
  const diff: number[] = [];
  for (let i = 0; i < segs.length; i += 4) {
    const u1 = segs[i], v1 = segs[i + 1], u2 = segs[i + 2], v2 = segs[i + 3];
    const mu = 0.5 * (u1 + u2);
    const mv = 0.5 * (v1 + v2);
    const gx = Math.floor(mu * inv);
    const gy = Math.floor(mv * inv);
    let hit = false;
    outer: for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        const arr = grid.get(`${gx + dx},${gy + dy}`);
        if (!arr) continue;
        for (let k = 0; k < arr.length; k += 2) {
          const du = mu - arr[k], dv = mv - arr[k + 1];
          if (du * du + dv * dv <= tol2) {
            hit = true;
            break outer;
          }
        }
      }
    }
    if (hit) match.push(u1, v1, u2, v2);
    else diff.push(u1, v1, u2, v2);
  }
  return { match: Float32Array.from(match), diff: Float32Array.from(diff) };
}

function drawSliceCanvas(
  canvas: HTMLCanvasElement,
  axIdx: 0 | 1 | 2,
  pred: Float32Array,
  gt: Float32Array,
  prep: Float32Array,
  ant: Float32Array,
  boundsMin: number[],
  boundsMax: number[],
  vis: LayerVis,
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 320;
  const h = canvas.clientHeight || 300;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#0b1322";
  ctx.fillRect(0, 0, w, h);

  const uIdx = axIdx === 0 ? 1 : 0;
  const vIdx = axIdx === 2 ? 1 : 2;
  const pad = 2.2;
  const uMin = boundsMin[uIdx] - pad;
  const uMax = boundsMax[uIdx] + pad;
  const vMin = boundsMin[vIdx] - pad;
  const vMax = boundsMax[vIdx] + pad;
  const span = Math.max(uMax - uMin, vMax - vMin, 2);
  const uMid = 0.5 * (uMin + uMax);
  const vMid = 0.5 * (vMin + vMax);
  const scale = (Math.min(w, h) - 24) / span;
  const toX = (u: number) => w * 0.5 + (u - uMid) * scale;
  const toY = (v: number) => h * 0.5 - (v - vMid) * scale;

  const g0u = Math.floor(uMid - span * 0.6);
  const g1u = Math.ceil(uMid + span * 0.6);
  const g0v = Math.floor(vMid - span * 0.6);
  const g1v = Math.ceil(vMid + span * 0.6);
  for (let u = g0u; u <= g1u; u++) {
    const x = toX(u);
    ctx.strokeStyle = u % 5 === 0 ? "rgba(148, 163, 184, 0.22)" : "rgba(148, 163, 184, 0.08)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  }
  for (let v = g0v; v <= g1v; v++) {
    const y = toY(v);
    ctx.strokeStyle = v % 5 === 0 ? "rgba(148, 163, 184, 0.22)" : "rgba(148, 163, 184, 0.08)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  const drawFlat = (segs: Float32Array, color: string, width: number, dash: number[] = []) => {
    if (!segs.length) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (let i = 0; i < segs.length; i += 4) {
      ctx.moveTo(toX(segs[i]), toY(segs[i + 1]));
      ctx.lineTo(toX(segs[i + 2]), toY(segs[i + 3]));
    }
    ctx.stroke();
    ctx.restore();
  };

  if (vis.ant) drawFlat(ant, "rgba(148, 163, 184, 0.55)", 1.2, [4, 3]);
  if (vis.prep) drawFlat(prep, "rgba(233, 220, 203, 0.72)", 1.3, [3, 2]);
  if (vis.pred && vis.gt && pred.length > 0 && gt.length > 0) {
    // 明确区分三类：亮绿=两者重合(≤0.15mm)，金色=仅原始牙(偏离/缺失)，青色=仅生成牙(偏离/独有)
    const pSplit = splitOverlap(pred, gt, 0.15);
    const gSplit = splitOverlap(gt, pred, 0.15);
    drawFlat(gSplit.diff, "#ffc857", 2.2);
    drawFlat(pSplit.diff, "#19d3e6", 2.2);
    drawFlat(pSplit.match, "#22c55e", 2.5);
  } else {
    if (vis.gt) drawFlat(gt, "#ffc857", 2.2);
    if (vis.pred) drawFlat(pred, "#19d3e6", 2.2);
  }

  const barPx = 2 * scale;
  ctx.fillStyle = "rgba(226, 232, 240, 0.78)";
  ctx.fillRect(12, h - 16, barPx, 2);
  ctx.font = "11px monospace";
  ctx.fillText("2 mm", 12 + barPx + 6, h - 12);
}

interface LoadedMeshes {
  pred: FastMesh;
  gt: FastMesh | null;
  prep: FastMesh | null;
  ant: FastMesh | null;
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
}

export function TriSliceModal({ caseId, fdis, generatedFiles, originalFiles, antagonistFile, version, onClose }: Props) {
  const [fdi, setFdi] = useState(fdis[0]);
  const [stepMm, setStepMm] = useState(0.05);
  const [meshes, setMeshes] = useState<LoadedMeshes | null>(null);
  const [summary, setSummary] = useState<TriSliceResponse["summary"]>(null);
  const [coords, setCoords] = useState<{ x: number; y: number; z: number } | null>(null);
  const [syncPct, setSyncPct] = useState(50);
  const [playing, setPlaying] = useState(false);
  const [vis, setVis] = useState<LayerVis>({ pred: true, gt: true, prep: true, ant: true });
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const canvasRefs = useRef<Record<"x" | "y" | "z", HTMLCanvasElement | null>>({ x: null, y: null, z: null });

  // 1) 加载本地网格到前端内存（后续拖动滑块 0 网络请求，60 FPS 实时重绘）
  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setErr(null);
    setMeshes(null);
    setSummary(null);

    const gen = generatedFiles[fdi];
    const predUrl = api.fileUrl(caseId, `result/${gen.file}`, version);
    const gtUrl = originalFiles[fdi] ? api.fileUrl(caseId, originalFiles[fdi]) : null;
    const prepUrl = gen.prepFile ? api.fileUrl(caseId, `result/${gen.prepFile}`, version) : null;
    const antUrl = antagonistFile ? api.fileUrl(caseId, antagonistFile) : null;

    const loadOpt = (url: string | null) =>
      url
        ? loadGeometry(url)
            .then((g) => buildFastMesh(g))
            .catch(() => null)
        : Promise.resolve(null);

    Promise.all([loadGeometry(predUrl).then(buildFastMesh), loadOpt(gtUrl), loadOpt(prepUrl), loadOpt(antUrl)])
      .then(([pred, gt, prep, ant]) => {
        if (cancelled) return;
        const bmin: [number, number, number] = gt
          ? [Math.min(pred.bmin[0], gt.bmin[0]), Math.min(pred.bmin[1], gt.bmin[1]), Math.min(pred.bmin[2], gt.bmin[2])]
          : [...pred.bmin];
        const bmax: [number, number, number] = gt
          ? [Math.max(pred.bmax[0], gt.bmax[0]), Math.max(pred.bmax[1], gt.bmax[1]), Math.max(pred.bmax[2], gt.bmax[2])]
          : [...pred.bmax];
        setMeshes({ pred, gt, prep, ant, boundsMin: bmin, boundsMax: bmax });
        setSyncPct(50);
        setPlaying(false);
        setCoords({
          x: Number((0.5 * (bmin[0] + bmax[0])).toFixed(2)),
          y: Number((0.5 * (bmin[1] + bmax[1])).toFixed(2)),
          z: Number((0.5 * (bmin[2] + bmax[2])).toFixed(2)),
        });
      })
      .catch((e) => !cancelled && setErr(String(e)))
      .finally(() => !cancelled && setLoading(false));

    // 2) 后台异步拉取一次整轴汇总指标（最差切片坐标 / 牙尖高度差），不阻塞滑块交互
    api
      .triplanarSlices(caseId, fdi, { step: 0.25 })
      .then((res) => {
        if (!cancelled && res.summary) setSummary(res.summary);
      })
      .catch(() => {});

    return () => {
      cancelled = true;
    };
  }, [caseId, fdi, generatedFiles, originalFiles, antagonistFile, version]);

  const applySyncPct = (pct: number) => {
    setSyncPct(pct);
    if (!meshes) return;
    const t = pct / 100;
    setCoords({
      x: Number((meshes.boundsMin[0] + (meshes.boundsMax[0] - meshes.boundsMin[0]) * t).toFixed(2)),
      y: Number((meshes.boundsMin[1] + (meshes.boundsMax[1] - meshes.boundsMin[1]) * t).toFixed(2)),
      z: Number((meshes.boundsMin[2] + (meshes.boundsMax[2] - meshes.boundsMin[2]) * t).toFixed(2)),
    });
  };

  useEffect(() => {
    if (!playing || !meshes) return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      setSyncPct((prev) => {
        const next = (prev + dt * 18) % 100;
        const t = next / 100;
        setCoords({
          x: Number((meshes.boundsMin[0] + (meshes.boundsMax[0] - meshes.boundsMin[0]) * t).toFixed(2)),
          y: Number((meshes.boundsMin[1] + (meshes.boundsMax[1] - meshes.boundsMin[1]) * t).toFixed(2)),
          z: Number((meshes.boundsMin[2] + (meshes.boundsMax[2] - meshes.boundsMin[2]) * t).toFixed(2)),
        });
        return next;
      });
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, meshes]);

  // 实时计算当前 X / Y / Z 三层轮廓与局部误差（纯前端 < 2 ms）
  const liveSlices = useMemo(() => {
    if (!meshes || !coords) return null;
    const out: Record<"x" | "y" | "z", { pred: Float32Array; gt: Float32Array; prep: Float32Array; ant: Float32Array; metrics: ReturnType<typeof computeLocalSliceMetrics> }> = {} as never;
    for (const { key, idx } of AXIS_META) {
      const c = coords[key];
      const uIdx = idx === 0 ? 1 : 0;
      const vIdx = idx === 2 ? 1 : 2;
      const clip: [number, number, number, number] = [
        meshes.boundsMin[uIdx] - 5,
        meshes.boundsMax[uIdx] + 5,
        meshes.boundsMin[vIdx] - 5,
        meshes.boundsMax[vIdx] + 5,
      ];
      const pred = sliceFastMesh(meshes.pred, idx, c);
      const gt = sliceFastMesh(meshes.gt, idx, c);
      const prep = sliceFastMesh(meshes.prep, idx, c);
      const ant = sliceFastMesh(meshes.ant, idx, c, clip);
      const metrics = meshes.gt ? computeLocalSliceMetrics(pred, gt, idx) : null;
      out[key] = { pred, gt, prep, ant, metrics };
    }
    return out;
  }, [meshes, coords]);

  useEffect(() => {
    if (!meshes || !liveSlices) return;
    for (const { key, idx } of AXIS_META) {
      const cv = canvasRefs.current[key];
      const sl = liveSlices[key];
      if (cv && sl) {
        drawSliceCanvas(cv, idx, sl.pred, sl.gt, sl.prep, sl.ant, meshes.boundsMin, meshes.boundsMax, vis);
      }
    }
  }, [meshes, liveSlices, vis]);

  const btnStyle: React.CSSProperties = {
    width: "auto",
    padding: "3px 10px",
    fontSize: 11,
    background: "#1e293b",
    color: "#e2e8f0",
    border: "1px solid #334155",
    borderRadius: 6,
    cursor: "pointer",
  };

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 80,
        background: "rgba(6, 10, 20, 0.82)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: 16,
      }}
      onClick={onClose}
    >
      <div
        style={{
          width: "min(1260px, 96vw)",
          maxHeight: "94vh",
          overflowY: "auto",
          background: "#0f172a",
          border: "1px solid #26354d",
          borderRadius: 12,
          padding: 16,
          color: "#e2e8f0",
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12, flexWrap: "wrap" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
            <b style={{ fontSize: 16 }}>XYZ 三轴 CT 式 2D 剖面对比</b>
            {fdis.length > 1 && (
              <select value={fdi} onChange={(e) => setFdi(Number(e.target.value))} style={{ width: "auto" }}>
                {fdis.map((f) => (
                  <option key={f} value={f}>
                    牙号 {f}
                  </option>
                ))}
              </select>
            )}
            <label style={{ display: "inline-flex", alignItems: "center", gap: 6, margin: 0, fontSize: 12 }}>
              滑块步长
              <select value={stepMm} onChange={(e) => setStepMm(Number(e.target.value))} style={{ width: "auto", padding: "2px 6px" }}>
                <option value={0.01}>0.01 mm（极细）</option>
                <option value={0.05}>0.05 mm（精细）</option>
                <option value={0.1}>0.10 mm（标准）</option>
              </select>
            </label>
          </div>
          <button type="button" onClick={onClose} style={{ ...btnStyle, fontSize: 13, padding: "4px 12px" }}>
            关闭 ×
          </button>
        </div>

        <div style={{ display: "flex", gap: 14, flexWrap: "wrap", alignItems: "center", margin: "10px 0", fontSize: 12, color: "#cbd5e1" }}>
          <span><i style={{ display: "inline-block", width: 14, height: 3, background: "#22c55e", verticalAlign: "middle", marginRight: 5 }} />重合贴合 (≤0.15mm)</span>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 4, margin: 0, cursor: "pointer" }}>
            <input type="checkbox" checked={vis.pred} onChange={(e) => setVis((v) => ({ ...v, pred: e.target.checked }))} />
            <i style={{ display: "inline-block", width: 14, height: 3, background: "#19d3e6" }} />仅生成牙
          </label>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 4, margin: 0, cursor: "pointer" }}>
            <input type="checkbox" checked={vis.gt} onChange={(e) => setVis((v) => ({ ...v, gt: e.target.checked }))} />
            <i style={{ display: "inline-block", width: 14, height: 3, background: "#ffc857" }} />仅原始牙
          </label>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 4, margin: 0, cursor: "pointer" }}>
            <input type="checkbox" checked={vis.prep} onChange={(e) => setVis((v) => ({ ...v, prep: e.target.checked }))} />
            <i style={{ display: "inline-block", width: 14, height: 2, borderTop: "2px dashed #e9dccb" }} />预备体
          </label>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 4, margin: 0, cursor: "pointer" }}>
            <input type="checkbox" checked={vis.ant} onChange={(e) => setVis((v) => ({ ...v, ant: e.target.checked }))} />
            <i style={{ display: "inline-block", width: 14, height: 2, borderTop: "2px dashed #94a3b8" }} />对颌牙
          </label>
          {summary && summary.cusp_max_diff_mm !== null && (
            <span style={{ marginLeft: "auto", color: Math.abs(summary.cusp_max_diff_mm) > 0.3 ? "#fca5a5" : "#86efac" }}>
              牙尖最高点差 ΔZ：{summary.cusp_max_diff_mm >= 0 ? "+" : ""}{summary.cusp_max_diff_mm.toFixed(2)} mm · 顶部 5% 高度差：{summary.cusp_p95_diff_mm! >= 0 ? "+" : ""}{summary.cusp_p95_diff_mm!.toFixed(2)} mm
            </span>
          )}
        </div>

        {loading && <p className="hint">正在加载三维网格用于实时剖面…</p>}
        {err && <p className="error">{err}</p>}

        {meshes && coords && liveSlices && (
          <>
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 12,
              background: "#0b1322",
              border: "1px solid #1e293b",
              borderRadius: 8,
              padding: "8px 12px",
              marginBottom: 12,
            }}
          >
            <b style={{ fontSize: 12, whiteSpace: "nowrap" }}>三轴同步滑动</b>
            <input
              type="range"
              min={0}
              max={100}
              step={0.2}
              value={syncPct}
              onChange={(e) => {
                setPlaying(false);
                applySyncPct(Number(e.target.value));
              }}
              style={{ flex: 1, margin: 0 }}
            />
            <span style={{ fontSize: 12, fontFamily: "monospace", color: "#38bdf8", minWidth: 46, textAlign: "right" }}>
              {syncPct.toFixed(1)}%
            </span>
            <button
              type="button"
              style={playing ? { ...btnStyle, background: "#0e7490", borderColor: "#22d3ee", color: "#ecfeff" } : btnStyle}
              onClick={() => setPlaying((p) => !p)}
            >
              {playing ? "暂停扫描" : "自动扫描"}
            </button>
            <button
              type="button"
              style={btnStyle}
              onClick={() => {
                setPlaying(false);
                applySyncPct(50);
              }}
            >
              全部居中
            </button>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 12 }}>
            {AXIS_META.map(({ key, idx, title, plane, hint }) => {
              const axSum: SliceAxisSummary | undefined = summary?.axes[key];
              const sl = liveSlices[key];
              const lo = meshes.boundsMin[idx];
              const hi = meshes.boundsMax[idx];
              const ctr = 0.5 * (lo + hi);
              return (
                <div key={key} style={{ background: "#0b1322", border: "1px solid #1e293b", borderRadius: 8, padding: 10 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 4 }}>
                    <b>{title} <small style={{ color: "#94a3b8", fontWeight: 400 }}>({plane})</small></b>
                    <span style={{ fontSize: 12, fontFamily: "monospace", color: "#38bdf8" }}>{coords[key].toFixed(2)} mm</span>
                  </div>
                  <div style={{ fontSize: 11, color: "#94a3b8", marginBottom: 6 }}>{hint}</div>
                  <canvas
                    ref={(el) => {
                      canvasRefs.current[key] = el;
                    }}
                    style={{ width: "100%", height: 300, display: "block", borderRadius: 6, border: "1px solid #1e293b" }}
                  />
                  <input
                    type="range"
                    min={lo}
                    max={hi}
                    step={stepMm}
                    value={coords[key]}
                    onChange={(e) => setCoords((prev) => (prev ? { ...prev, [key]: Number(e.target.value) } : prev))}
                    style={{ width: "100%", marginTop: 8 }}
                  />
                  <div style={{ display: "flex", justifyContent: "space-between", gap: 6, marginTop: 6 }}>
                    <button
                      type="button"
                      style={btnStyle}
                      onClick={() => setCoords((prev) => (prev ? { ...prev, [key]: Number(ctr.toFixed(2)) } : prev))}
                    >
                      中心 ({ctr.toFixed(2)})
                    </button>
                    {axSum && axSum.worst_mean_mm !== null && (
                      <button
                        type="button"
                        style={{ ...btnStyle, background: "#3b1720", borderColor: "#ef4444", color: "#fecaca" }}
                        onClick={() => setCoords((prev) => (prev ? { ...prev, [key]: axSum.worst_coord_mm } : prev))}
                      >
                        最差切片 ({axSum.worst_coord_mm.toFixed(2)} · {axSum.worst_mean_mm.toFixed(2)}mm)
                      </button>
                    )}
                  </div>
                  <div style={{ marginTop: 6, fontSize: 11, color: "#cbd5e1", lineHeight: 1.5 }}>
                    {axSum && axSum.mean_mm !== null ? (
                      <>
                        整轴均值：<b>{axSum.mean_mm.toFixed(2)} mm</b>（P95 {axSum.p95_mm?.toFixed(2)}）<br />
                      </>
                    ) : meshes.gt ? (
                      <>正在后台计算整轴汇总…<br /></>
                    ) : (
                      <>无原始牙真值（仅显示生成轮廓与预备体/对颌）<br /></>
                    )}
                    {sl.metrics && (
                      <>
                        当前层：均值 <b>{sl.metrics.mean_mm.toFixed(2)}</b> / 最大 {sl.metrics.max_mm.toFixed(2)} mm
                        {sl.metrics.top_diff_mm != null && ` · 峰高差 ${sl.metrics.top_diff_mm >= 0 ? "+" : ""}${sl.metrics.top_diff_mm.toFixed(2)} mm`}
                      </>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
          </>
        )}
      </div>
    </div>
  );
}
