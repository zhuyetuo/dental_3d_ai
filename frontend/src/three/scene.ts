// 查看器和编辑器共用的 Three.js 场景、加载和叠加层。
import { RefObject, useEffect, useRef } from "react";
import * as THREE from "three";
import { ArcballControls } from "three/examples/jsm/controls/ArcballControls.js";
import { OBJLoader } from "three/examples/jsm/loaders/OBJLoader.js";
import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";

export interface SceneContext {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  controls: ArcballControls;
  /** 主模型放这里 */
  content: THREE.Group;
  /** 生成牙、牙颈线等叠加层放这里 */
  overlays: THREE.Group;
  light: THREE.DirectionalLight;
}

/** 创建渲染器、灯光、相机和轨道控制，挂到 host 上；组件卸载时释放。 */
export function useScene(host: RefObject<HTMLDivElement>): RefObject<SceneContext | null> {
  const ctx = useRef<SceneContext | null>(null);

  useEffect(() => {
    const el = host.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(window.devicePixelRatio);
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = null; // 透明：背景由页面的渐变给出（style.css 里的 main）
    scene.add(new THREE.HemisphereLight(0xffffff, 0x444455, 1.2));
    const light = new THREE.DirectionalLight(0xffffff, 1.5);
    light.position.set(30, -40, 80);
    scene.add(light);
    const content = new THREE.Group();
    const overlays = new THREE.Group();
    scene.add(content, overlays);

    const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 2000);
    camera.up.set(0, 0, 1);
    camera.position.set(0, -80, 80);
    // 随相机移动的补光灯（行业口腔 CAD 标配：翻到牙冠组织面/底面时依然清晰照亮）
    const headLight = new THREE.DirectionalLight(0xffffff, 0.85);
    headLight.position.set(0, 0, 1);
    camera.add(headLight);
    scene.add(camera);

    // 行业标准 ArcballControls（类似 exocad / 3Shape / MeshLab）：
    // - 左键/单指：屏幕空间自由球面旋转，无极点锁死、无翻转、完全跟手
    // - 右键/双指拖动：屏幕平面平移
    // - 滚轮/双指捏合：朝向指针/捏合中心平滑缩放
    renderer.domElement.style.touchAction = "none";
    const controls = new ArcballControls(camera, renderer.domElement, null);
    controls.setGizmosVisible(false);
    // 稳重、跟手的 CAD 手感：松手即停（不乱飞转）、增大虚拟球半径降低旋转灵敏度、缩放更细腻
    controls.enableAnimations = false;
    controls.radiusFactor = 1.45;
    controls.cursorZoom = false;
    controls.adjustNearFar = false;
    controls.scaleFactor = 1.04;
    controls.minDistance = 12;
    controls.maxDistance = 180;
    ctx.current = { renderer, scene, camera, controls, content, overlays, light };

    const resize = () => {
      const { clientWidth: w, clientHeight: h } = el;
      renderer.setSize(w, h);
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(el);
    resize();

    let frame = 0;
    const loop = () => {
      controls.update();
      renderer.render(scene, camera);
      frame = requestAnimationFrame(loop);
    };
    loop();
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      controls.dispose();
      renderer.dispose();
      el.removeChild(renderer.domElement);
      ctx.current = null;
    };
  }, [host]);

  return ctx;
}

/** 按扩展名选择解析器。 */
export function loadGeometry(url: string): Promise<THREE.BufferGeometry> {
  const ext = url.split("?")[0].split(".").pop()?.toLowerCase();
  return new Promise((resolve, reject) => {
    if (ext === "ply") new PLYLoader().load(url, resolve, undefined, reject);
    else if (ext === "obj")
      new OBJLoader().load(
        url,
        (group) => {
          const mesh = group.children.find((c): c is THREE.Mesh => c instanceof THREE.Mesh);
          if (mesh) resolve(mesh.geometry);
          else reject(new Error(`${url} 中没有网格`));
        },
        undefined,
        reject,
      );
    else new STLLoader().load(url, resolve, undefined, reject);
  });
}

export interface ViewFrame {
  up: THREE.Vector3;
  front: THREE.Vector3;
}

/** 根据分割标签与网格几何自动计算统一的解剖学视角坐标系（up = 咬合面朝向，front = 前牙/颊侧朝向）。
 * 解决 Teeth3DS（+Z 朝上）、Bite2Text（坐标各异）、局部牙弓（+Y 朝上）打开时角度不统一的问题。 */
export function computeArchViewFrame(geometry: THREE.BufferGeometry, labels?: ArrayLike<number>): ViewFrame | undefined {
  const pos = geometry.getAttribute("position");
  if (!pos || pos.count < 30) return undefined;
  if (!geometry.getAttribute("normal")) geometry.computeVertexNormals();
  const nrm = geometry.getAttribute("normal");

  const toothSum = new Map<number, [number, number, number, number]>();
  const cTeeth = new THREE.Vector3();
  const cGum = new THREE.Vector3();
  const nTeeth = new THREE.Vector3();
  let nT = 0, nG = 0;

  for (let i = 0; i < pos.count; i++) {
    const fdi = labels ? labels[i] : 1;
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    if (fdi > 0) {
      cTeeth.x += x; cTeeth.y += y; cTeeth.z += z; nT++;
      if (nrm) { nTeeth.x += nrm.getX(i); nTeeth.y += nrm.getY(i); nTeeth.z += nrm.getZ(i); }
      let acc = toothSum.get(fdi);
      if (!acc) { acc = [0, 0, 0, 0]; toothSum.set(fdi, acc); }
      acc[0] += x; acc[1] += y; acc[2] += z; acc[3] += 1;
    } else {
      cGum.x += x; cGum.y += y; cGum.z += z; nG++;
    }
  }
  if (nT < 20) return undefined;
  cTeeth.divideScalar(nT);
  if (nG > 20) cGum.divideScalar(nG);

  const centroids: { fdi: number; c: THREE.Vector3 }[] = [];
  for (const [fdi, [sx, sy, sz, cnt]] of toothSum.entries()) {
    if (cnt >= 10) centroids.push({ fdi, c: new THREE.Vector3(sx / cnt, sy / cnt, sz / cnt) });
  }

  const pts = centroids.length >= 5 ? centroids.map((t) => t.c) : null;
  let cxx = 0, cxy = 0, cxz = 0, cyy = 0, cyz = 0, czz = 0;
  if (pts) {
    const mean = new THREE.Vector3();
    for (const p of pts) mean.add(p);
    mean.divideScalar(pts.length);
    for (const p of pts) {
      const dx = p.x - mean.x, dy = p.y - mean.y, dz = p.z - mean.z;
      cxx += dx * dx; cxy += dx * dy; cxz += dx * dz;
      cyy += dy * dy; cyz += dy * dz; czz += dz * dz;
    }
  } else {
    const step = Math.max(1, Math.floor(pos.count / 2000));
    for (let i = 0; i < pos.count; i += step) {
      if (labels && labels[i] <= 0) continue;
      const dx = pos.getX(i) - cTeeth.x, dy = pos.getY(i) - cTeeth.y, dz = pos.getZ(i) - cTeeth.z;
      cxx += dx * dx; cxy += dx * dy; cxz += dx * dz;
      cyy += dy * dy; cyz += dy * dz; czz += dz * dz;
    }
  }

  const A = [
    [cxx, cxy, cxz],
    [cxy, cyy, cyz],
    [cxz, cyz, czz],
  ];
  const V = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  for (let iter = 0; iter < 20; iter++) {
    let p = 0, q = 1, maxOff = Math.abs(A[0][1]);
    if (Math.abs(A[0][2]) > maxOff) { p = 0; q = 2; maxOff = Math.abs(A[0][2]); }
    if (Math.abs(A[1][2]) > maxOff) { p = 1; q = 2; maxOff = Math.abs(A[1][2]); }
    if (maxOff < 1e-10) break;
    const phi = 0.5 * Math.atan2(2 * A[p][q], A[q][q] - A[p][p]);
    const c = Math.cos(phi), s = Math.sin(phi);
    const app = A[p][p], aqq = A[q][q], apq = A[p][q];
    A[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    A[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    A[p][q] = A[q][p] = 0;
    const r = 3 - p - q;
    const arp = A[r][p], arq = A[r][q];
    A[r][p] = A[p][r] = c * arp - s * arq;
    A[r][q] = A[q][r] = s * arp + c * arq;
    for (let k = 0; k < 3; k++) {
      const vkp = V[k][p], vkq = V[k][q];
      V[k][p] = c * vkp - s * vkq;
      V[k][q] = s * vkp + c * vkq;
    }
  }
  const eigs = [A[0][0], A[1][1], A[2][2]];
  let minIdx = 0;
  if (eigs[1] < eigs[minIdx]) minIdx = 1;
  if (eigs[2] < eigs[minIdx]) minIdx = 2;
  const up = new THREE.Vector3(V[0][minIdx], V[1][minIdx], V[2][minIdx]).normalize();

  const refUp = nG > 20 ? cTeeth.clone().sub(cGum) : nTeeth.clone();
  if (refUp.lengthSq() > 1e-6 && up.dot(refUp) < 0) up.negate();

  const cFront = new THREE.Vector3(), cBack = new THREE.Vector3();
  let nF = 0, nB = 0;
  for (const t of centroids) {
    const posInQuad = t.fdi % 10;
    if (posInQuad >= 1 && posInQuad <= 3) { cFront.add(t.c); nF++; }
    else if (posInQuad >= 5) { cBack.add(t.c); nB++; }
  }
  let front = new THREE.Vector3();
  if (nF > 0 && nB > 0) {
    front.copy(cFront.divideScalar(nF)).sub(cBack.divideScalar(nB));
  } else if (centroids.length >= 2) {
    const sorted = [...centroids].sort((a, b) => a.fdi - b.fdi);
    const md = sorted[sorted.length - 1].c.clone().sub(sorted[0].c);
    front.crossVectors(up, md);
  }
  front.addScaledVector(up, -front.dot(up));
  if (front.lengthSq() < 1e-6) {
    const fallback = Math.abs(up.z) < 0.9 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(0, -1, 0);
    front.copy(fallback).addScaledVector(up, -fallback.dot(up));
  }
  front.normalize();
  return { up, front };
}

/** 按包围球中心和半径对准相机（有解剖坐标系 frame 时自动统一到前上方 45° 咬合视角）。 */
export function frameBounds(ctx: SceneContext, center: THREE.Vector3, radius: number, frame?: ViewFrame) {
  const r = Math.max(radius, 5);
  (ctx.controls as unknown as { target: THREE.Vector3 }).target.copy(center);
  if (frame) {
    ctx.camera.up.copy(frame.up);
    ctx.camera.position
      .copy(center)
      .addScaledVector(frame.front, r * 1.35)
      .addScaledVector(frame.up, r * 1.65);
    ctx.light.position
      .copy(center)
      .addScaledVector(frame.front, r * 1.8)
      .addScaledVector(frame.up, r * 3.0);
  } else {
    ctx.camera.up.set(0, 0, 1);
    ctx.camera.position.copy(center).add(new THREE.Vector3(0, -r * 1.6, r * 1.6));
  }
  // 按当前模型尺寸（全颌 vs 局部单冠）动态锁定缩放上下限，既能贴近看颈缘/牙尖，又不会缩成小点或穿模
  ctx.controls.minDistance = Math.max(r * 0.55, 8);
  ctx.controls.maxDistance = Math.max(r * 4.0, 55);
  ctx.camera.lookAt(center);
  ctx.controls.update();
  ctx.controls.saveState();
}

/** 相机对准模型（有解剖坐标系 frame 时自动统一到前上方 45° 咬合视角）。 */
export function frameCamera(ctx: SceneContext, geometry: THREE.BufferGeometry, frame?: ViewFrame) {
  geometry.computeBoundingSphere();
  const { center, radius } = geometry.boundingSphere!;
  frameBounds(ctx, center, radius, frame);
}

/** 局部视图裁切半径（mm）：覆盖预备体、近远中邻牙、周边牙龈与对颌咬合牙。 */
export const LOCAL_CROP_RADIUS_MM = 12.5;

function pointWithinRadius(x: number, y: number, z: number, centers: THREE.Vector3[], r2: number): boolean {
  for (let i = 0; i < centers.length; i++) {
    const c = centers[i];
    const dx = x - c.x, dy = y - c.y, dz = z - c.z;
    if (dx * dx + dy * dy + dz * dz <= r2) return true;
  }
  return false;
}

/** 仅保留索引网格中顶点标签全部属于 keepLabels 的三角形（用于局部视图只保留左右邻牙）。 */
export function filterIndexByLabels(
  fullIndex: THREE.BufferAttribute,
  labels: ArrayLike<number>,
  keepLabels: Set<number>,
): THREE.BufferAttribute {
  const idx = fullIndex.array;
  const kept: number[] = [];
  for (let i = 0; i + 2 < idx.length; i += 3) {
    const a = idx[i], b = idx[i + 1], c = idx[i + 2];
    if (keepLabels.has(labels[a]) && keepLabels.has(labels[b]) && keepLabels.has(labels[c])) {
      kept.push(a, b, c);
    }
  }
  return new THREE.BufferAttribute(new Uint32Array(kept), 1);
}

/** 仅保留索引网格中位于 centers 半径 radius 内的三角形，返回新的索引属性（不改动顶点缓冲和标签）。 */
export function filterIndexNearCenters(
  geometry: THREE.BufferGeometry,
  fullIndex: THREE.BufferAttribute,
  centers: THREE.Vector3[],
  radius = LOCAL_CROP_RADIUS_MM,
): THREE.BufferAttribute {
  const pos = geometry.getAttribute("position");
  const idx = fullIndex.array;
  const r2 = radius * radius;
  const kept: number[] = [];
  for (let i = 0; i + 2 < idx.length; i += 3) {
    const a = idx[i], b = idx[i + 1], c = idx[i + 2];
    if (
      pointWithinRadius(pos.getX(a), pos.getY(a), pos.getZ(a), centers, r2) &&
      pointWithinRadius(pos.getX(b), pos.getY(b), pos.getZ(b), centers, r2) &&
      pointWithinRadius(pos.getX(c), pos.getY(c), pos.getZ(c), centers, r2)
    ) {
      kept.push(a, b, c);
    }
  }
  return new THREE.BufferAttribute(new Uint32Array(kept), 1);
}

/** 裁切任意网格（支持 indexed PLY 和 non-indexed STL），只保留靠近 centers 的局部三角形。 */
export function filterGeometryNearCenters(
  geometry: THREE.BufferGeometry,
  centers: THREE.Vector3[],
  radius = LOCAL_CROP_RADIUS_MM,
): THREE.BufferGeometry {
  if (!centers.length) return geometry;
  if (geometry.index) {
    const localIdx = filterIndexNearCenters(geometry, geometry.index, centers, radius);
    if (localIdx.count === 0) return geometry;
    const out = geometry.clone();
    out.setIndex(localIdx);
    out.computeBoundingBox();
    out.computeBoundingSphere();
    return out;
  }
  const pos = geometry.getAttribute("position");
  const r2 = radius * radius;
  const kept: number[] = [];
  for (let i = 0; i + 2 < pos.count; i += 3) {
    const ax = pos.getX(i), ay = pos.getY(i), az = pos.getZ(i);
    const bx = pos.getX(i + 1), by = pos.getY(i + 1), bz = pos.getZ(i + 1);
    const cx = pos.getX(i + 2), cy = pos.getY(i + 2), cz = pos.getZ(i + 2);
    if (
      pointWithinRadius(ax, ay, az, centers, r2) &&
      pointWithinRadius(bx, by, bz, centers, r2) &&
      pointWithinRadius(cx, cy, cz, centers, r2)
    ) {
      kept.push(ax, ay, az, bx, by, bz, cx, cy, cz);
    }
  }
  if (!kept.length) return geometry;
  const out = new THREE.BufferGeometry();
  out.setAttribute("position", new THREE.Float32BufferAttribute(kept, 3));
  out.computeVertexNormals();
  out.computeBoundingBox();
  out.computeBoundingSphere();
  return out;
}

export type Compare = "off" | "overlay" | "heat" | "original" | "side";

export interface Overlays {
  generatedUrls: string[];
  cervicalLines?: Record<string, number[][]>;
  showCervical: boolean;
  antagonistUrl?: string;
  /** 0 = 不显示，1 = 不透明（看对颌的凹凸面），中间是半透明 */
  antagonistOpacity?: number;
  originalUrls?: string[];
  /** 和原始牙对比：overlay = 半透明金色叠上去；heat = 生成的牙按到原始牙的距离上色；
   * original = 只看原始牙（生成的牙藏起来）；side = 原始牙挪到旁边并排 */
  compare?: Compare;
  /** 并排对比时原始牙挪开的距离（mm，在两颗牙宽度之外再加的间隔） */
  sideGap?: number;
  showTags?: boolean;
  /** 只看生成的牙（和原始牙）：牙弓、对颌都藏起来 */
  isolate?: boolean;
  /** 局部视图：只显示生成牙冠周边的局部牙弓、预备体和对颌（隐藏远处牙齿） */
  localOnly?: boolean;
  /** 局部视图的中心参考网格（通常是所有生成的牙冠 STL，即使隐藏生成牙冠时也能保持局部裁切） */
  focusUrls?: string[];
  /** 预备体（颈缘线以内的预备体表面，prep_<牙号>.stl）：牙弓藏起来时单独显示，并排时原始牙下面也放一份 */
  prepUrls?: string[];
  /** 牙冠不透明度（1 = 实心；调低能透过牙冠看预备体） */
  crownOpacity?: number;
  /** 预备体按到生成牙冠的间隙上色（看贴合） */
  fitHeat?: boolean;
  /** 剖面：null = 不剖；-1…1 = 剖切面在牙冠里的位置（垂直于视线，切掉靠近相机的一半） */
  section?: number | null;
}

const PREP_COLOR = 0xe9dccb;

/** 预备体每个顶点到生成牙冠（世界坐标顶点）最近点的距离 → 颜色：绿 ≤ 0.1 mm，黄 0.3 mm，红 ≥ 0.5 mm。 */
function colorByGap(prep: THREE.Mesh, crown: THREE.Mesh) {
  const pos = prep.geometry.getAttribute("position");
  const cp = crown.geometry.getAttribute("position");
  const off = crown.position;
  // 牙冠顶点按 1 mm 网格分桶，每个预备体顶点只查附近 27 个桶
  const cell = 1.0;
  const buckets = new Map<string, number[]>();
  const key = (x: number, y: number, z: number) => `${Math.floor(x / cell)},${Math.floor(y / cell)},${Math.floor(z / cell)}`;
  for (let j = 0; j < cp.count; j++) {
    const x = cp.getX(j) + off.x, y = cp.getY(j) + off.y, z = cp.getZ(j) + off.z;
    const k = key(x, y, z);
    let b = buckets.get(k);
    if (!b) buckets.set(k, (b = []));
    b.push(x, y, z);
  }
  const colors = new Float32Array(pos.count * 3);
  const stops: [number, number[]][] = [[0.1, [0.24, 0.86, 0.59]], [0.3, [1.0, 0.86, 0.3]], [0.5, [0.95, 0.25, 0.22]]];
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i) + prep.position.x, y = pos.getY(i) + prep.position.y, z = pos.getZ(i) + prep.position.z;
    const cx = Math.floor(x / cell), cy = Math.floor(y / cell), cz = Math.floor(z / cell);
    let best = Infinity;
    for (let a = -1; a <= 1; a++)
      for (let b2 = -1; b2 <= 1; b2++)
        for (let c = -1; c <= 1; c++) {
          const arr = buckets.get(`${cx + a},${cy + b2},${cz + c}`);
          if (!arr) continue;
          for (let j = 0; j < arr.length; j += 3) {
            const dx = arr[j] - x, dy = arr[j + 1] - y, dz = arr[j + 2] - z;
            const d = dx * dx + dy * dy + dz * dz;
            if (d < best) best = d;
          }
        }
    const d = Math.sqrt(best);
    let col = stops[2][1];
    if (d <= stops[0][0]) col = stops[0][1];
    else
      for (let k = 1; k < stops.length; k++)
        if (d <= stops[k][0]) {
          const t = (d - stops[k - 1][0]) / (stops[k][0] - stops[k - 1][0]);
          col = stops[k - 1][1].map((v, n) => v + (stops[k][1][n] - v) * t);
          break;
        }
    colors.set(col, i * 3);
  }
  prep.geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  const m = prep.material as THREE.MeshStandardMaterial;
  m.vertexColors = true;
  m.color.set(0xffffff);
  m.needsUpdate = true;
}

function prepMesh(geometry: THREE.BufferGeometry): THREE.Mesh {
  geometry.computeVertexNormals();
  // 预备体和牙弓网格里的同一块表面重合：往前挪一点深度，不闪
  const material = new THREE.MeshStandardMaterial({
    color: PREP_COLOR, roughness: 0.55, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1,
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.userData = { prep: true };
  mesh.raycast = () => {};
  return mesh;
}

/** 生成牙的每个顶点到原始牙最近顶点的距离 → 顶点颜色：绿 ≤ 0.2 mm，黄 0.5 mm，红 ≥ 1 mm；超过 1.5 mm 的（封底部分，原始牙没有）灰色。 */
function colorByDeviation(mesh: THREE.Mesh, center: THREE.Vector3, target: Float32Array) {
  const pos = mesh.geometry.getAttribute("position");
  const colors = new Float32Array(pos.count * 3);
  const stops: [number, number[]][] = [[0.2, [0.24, 0.86, 0.59]], [0.5, [1.0, 0.86, 0.3]], [1.0, [0.95, 0.25, 0.22]]];
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i) + center.x, y = pos.getY(i) + center.y, z = pos.getZ(i) + center.z;
    let best = Infinity;
    for (let j = 0; j < target.length; j += 3) {
      const dx = target[j] - x, dy = target[j + 1] - y, dz = target[j + 2] - z;
      const d = dx * dx + dy * dy + dz * dz;
      if (d < best) best = d;
    }
    const d = Math.sqrt(best);
    let c = [0.45, 0.5, 0.58];
    if (d <= stops[0][0]) c = stops[0][1];
    else if (d <= 1.5) {
      c = stops[2][1];
      for (let k = 1; k < stops.length; k++) {
        if (d <= stops[k][0]) {
          const t = (d - stops[k - 1][0]) / (stops[k][0] - stops[k - 1][0]);
          c = stops[k - 1][1].map((v, n) => v + (stops[k][1][n] - v) * t);
          break;
        }
      }
    }
    colors.set(c, i * 3);
  }
  mesh.geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  const m = mesh.material as THREE.MeshStandardMaterial;
  m.vertexColors = true;
  m.color.set(0xffffff);
  m.emissive.set(0x000000);
  m.needsUpdate = true;
}

export const GENERATED_COLOR = 0x19d3e6;
export const ORIGINAL_COLOR = 0xffc857;

/** 贴在牙上的小标签（始终朝向相机、不被遮挡）：一眼看出哪颗是生成的。 */
function makeTag(text: string, at: THREE.Vector3, color: string): THREE.Sprite {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 96;
  const g = canvas.getContext("2d")!;
  g.fillStyle = "rgba(7, 13, 26, 0.9)";
  g.strokeStyle = color;
  g.lineWidth = 6;
  g.beginPath();
  g.roundRect(4, 4, 248, 88, 40);
  g.fill();
  g.stroke();
  g.fillStyle = "#ffffff";
  g.font = "bold 44px system-ui, sans-serif";
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.fillText(text, 128, 50);
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(canvas), depthTest: false, transparent: true }));
  sprite.scale.set(6.4, 2.4, 1); // mm
  sprite.position.copy(at);
  sprite.renderOrder = 10;
  sprite.raycast = () => {};
  sprite.userData = { tag: true };
  return sprite;
}

/** 生成牙（高亮蓝色）和牙颈线（黄色线框）。返回取消函数，防止旧请求晚到时加进场景。 */
export function useOverlays(ctx: RefObject<SceneContext | null>, props: Overlays) {
  const { generatedUrls, cervicalLines, showCervical, antagonistUrl, originalUrls } = props;
  const antagonistOpacity = props.antagonistOpacity ?? 0;
  const compare = props.compare ?? "off";
  const showTags = props.showTags ?? true;
  const isolate = props.isolate ?? false;
  const localOnly = props.localOnly ?? false;
  const focusUrls = props.focusUrls;
  const sideGap = props.sideGap ?? 3;
  const prepUrls = props.prepUrls;
  const crownOpacity = props.crownOpacity ?? 1;
  const fitHeat = props.fitHeat ?? false;
  const section = props.section ?? null;
  useEffect(() => {
    const group = ctx.current?.overlays;
    if (!group) return;
    group.clear();
    let cancelled = false;
    const content = (ctx.current as unknown as { content?: THREE.Object3D }).content;
    // 并排对比时牙弓和对颌也藏起来：原始牙挪到旁边会和邻牙重叠
    const hideArch = isolate || compare === "side";
    if (content) content.visible = !hideArch;
    // 偏差色图要先拿到原始牙的顶点
    const originalPoints =
      compare === "heat" && originalUrls?.length
        ? Promise.all(originalUrls.map(loadGeometry)).then((gs) => {
            const arrays = gs.map((g) => g.getAttribute("position").array as Float32Array);
            const all = new Float32Array(arrays.reduce((n, a) => n + a.length, 0));
            let at = 0;
            for (const a of arrays) {
              all.set(a, at);
              at += a.length;
            }
            return all;
          })
        : null;

    const renderer = ctx.current?.renderer;
    const camera = ctx.current?.camera;
    const see = crownOpacity < 1 || section !== null; // 透明或剖开时两面都画，能看到牙冠内表面
    const generatedByFdi = new Map<string, Promise<THREE.Mesh>>();
    for (const url of compare === "original" ? [] : generatedUrls) {
      const fdiText = /(?:tooth|crown)_(\d+)\.stl/.exec(url)?.[1] ?? "";
      const p = loadGeometry(url).then((geometry) => {
        geometry.computeVertexNormals();
        // 几何中心移到原点、网格放回原位：手动调整（旋转、缩放）时绕牙自己的中心转
        geometry.computeBoundingBox();
        const center = geometry.boundingBox!.getCenter(new THREE.Vector3());
        geometry.translate(-center.x, -center.y, -center.z);
        const material = new THREE.MeshStandardMaterial({
          color: GENERATED_COLOR, emissive: 0x0a4a55, roughness: 0.3, metalness: 0.05,
          transparent: crownOpacity < 1, opacity: crownOpacity, depthWrite: crownOpacity >= 1, side: see ? THREE.DoubleSide : THREE.FrontSide,
        });
        const mesh = new THREE.Mesh(geometry, material);
        mesh.position.copy(center);
        const fdi = Number(fdiText || NaN);
        mesh.userData = { generated: true, fdi, url, center: center.clone() };
        if (cancelled) return mesh;
        group.add(mesh);
        if (showTags && Number.isFinite(fdi)) group.add(makeTag(`生成 ${fdi}`, center, "#19d3e6"));
        originalPoints?.then((points) => {
          if (!cancelled) colorByDeviation(mesh, center, points);
        });
        if (renderer && section !== null && camera) {
          // 剖切面垂直于视线、过牙冠中心（再按滑条前后移），切掉靠近相机的一半
          geometry.computeBoundingSphere();
          const dir = camera.getWorldDirection(new THREE.Vector3());
          const at = center.clone().addScaledVector(dir, section * geometry.boundingSphere!.radius);
          renderer.clippingPlanes = [new THREE.Plane(dir, -dir.dot(at))];
        }
        return mesh;
      });
      if (fdiText) generatedByFdi.set(fdiText, p);
    }
    if (renderer && section === null) renderer.clippingPlanes = [];
    // 预备体：牙弓藏起来时单独显示（看贴合时也显示，按间隙上色）；并排时原始牙下面放一份
    const sideOffset = new Map<string, Promise<THREE.Vector3>>();
    const sideMode: boolean = compare === "side";
    for (const url of prepUrls ?? []) {
      const fdiText = /prep_(\d+)\.stl/.exec(url)?.[1] ?? "";
      const inPlace: boolean = hideArch || localOnly || fitHeat || crownOpacity < 1 || section !== null || compare === "original";
      if (!inPlace && !sideMode) continue;
      loadGeometry(url).then((geometry) => {
        if (cancelled) return;
        if (inPlace) {
          const mesh = prepMesh(geometry);
          group.add(mesh);
          const gen = generatedByFdi.get(fdiText);
          if (fitHeat && gen) gen.then((crown) => !cancelled && colorByGap(mesh, crown));
        }
        if (sideMode) {
          const copy = prepMesh(geometry.clone());
          sideOffset.get(fdiText)?.then((v) => {
            if (cancelled) return;
            copy.position.copy(v);
            group.add(copy);
          });
        }
      });
    }
    if (compare === "overlay" || compare === "original" || compare === "side") {
      // 示例里被去掉的真牙（或技师设计的牙冠）：overlay 半透明金色叠在生成的牙上；original 只看它；side 挪到旁边并排
      for (const url of originalUrls ?? []) {
        const fdiKey = /original_(\d+)/.exec(url)?.[1] ?? "";
        let setOffset: (v: THREE.Vector3) => void = () => {};
        sideOffset.set(fdiKey, new Promise((resolve) => (setOffset = resolve)));
        loadGeometry(url).then((geometry) => {
          if (cancelled) return;
          geometry.computeVertexNormals();
          const solid = compare !== "overlay";
          const opacity = solid ? crownOpacity : 0.6;
          const material = new THREE.MeshStandardMaterial({
            color: ORIGINAL_COLOR, roughness: 0.4, side: THREE.DoubleSide, transparent: opacity < 1, opacity, depthWrite: opacity >= 1,
          });
          const mesh = new THREE.Mesh(geometry, material);
          mesh.userData = { original: true };
          mesh.raycast = () => {};
          geometry.computeBoundingBox();
          const box = geometry.boundingBox!;
          const center = box.getCenter(new THREE.Vector3());
          if (compare === "side") {
            // 沿屏幕的水平方向（相机的右方）挪开：一颗牙宽度 + 间隔，转了视角再切一次就按新方向排
            const right = new THREE.Vector3(1, 0, 0);
            if (camera) right.setFromMatrixColumn(camera.matrixWorld, 0).normalize();
            const size = box.getSize(new THREE.Vector3());
            const width = Math.abs(size.x * right.x) + Math.abs(size.y * right.y) + Math.abs(size.z * right.z);
            mesh.position.copy(right.multiplyScalar(width + sideGap));
          }
          setOffset(mesh.position.clone());
          group.add(mesh);
          const fdi = /original_(\d+)/.exec(url)?.[1];
          if (showTags && compare !== "overlay") group.add(makeTag(`原始 ${fdi ?? ""}`.trim(), center.clone().add(mesh.position), "#ffc857"));
        });
      }
    }
    const focusList = (focusUrls && focusUrls.length > 0) ? focusUrls : generatedUrls;
    const localCentersPromise: Promise<THREE.Vector3[]> | null =
      localOnly && focusList.length > 0
        ? Promise.all(
            focusList.map((url) =>
              loadGeometry(url).then((g) => {
                g.computeBoundingBox();
                return g.boundingBox!.getCenter(new THREE.Vector3());
              }),
            ),
          )
        : null;

    if (antagonistUrl && antagonistOpacity > 0 && !hideArch) {
      // 对颌：半透明，不参与拾取，只用来看生成的牙冠和它的咬合关系；局部视图下自动裁切到生成牙冠周边
      Promise.all([loadGeometry(antagonistUrl), localCentersPromise ?? Promise.resolve<THREE.Vector3[]>([])]).then(
        ([rawGeometry, centers]) => {
          if (cancelled) return;
          const geometry = centers.length > 0 ? filterGeometryNearCenters(rawGeometry, centers) : rawGeometry;
          geometry.computeVertexNormals();
          const material = new THREE.MeshStandardMaterial({
            color: 0xd5dde8, roughness: 0.6, side: THREE.DoubleSide,
            transparent: antagonistOpacity < 1, opacity: antagonistOpacity, depthWrite: antagonistOpacity >= 1,
          });
          const mesh = new THREE.Mesh(geometry, material);
          mesh.userData = { antagonist: true };
          mesh.raycast = () => {};
          group.add(mesh);
        },
      );
    }
    if (showCervical && cervicalLines) {
      const addCervicals = (centers: THREE.Vector3[]) => {
        if (cancelled) return;
        const material = new THREE.LineBasicMaterial({ color: 0xffeb3b });
        const r2 = LOCAL_CROP_RADIUS_MM * LOCAL_CROP_RADIUS_MM;
        for (const pts of Object.values(cervicalLines)) {
          if (centers.length > 0 && pts.length > 0) {
            let sx = 0, sy = 0, sz = 0;
            for (const [x, y, z] of pts) {
              sx += x; sy += y; sz += z;
            }
            if (!pointWithinRadius(sx / pts.length, sy / pts.length, sz / pts.length, centers, r2)) continue;
          }
          const geometry = new THREE.BufferGeometry().setFromPoints(pts.map(([x, y, z]) => new THREE.Vector3(x, y, z)));
          group.add(new THREE.LineLoop(geometry, material));
        }
      };
      if (localCentersPromise) {
        localCentersPromise.then(addCervicals);
      } else {
        addCervicals([]);
      }
    }
    return () => {
      cancelled = true;
    };
  }, [ctx, generatedUrls, cervicalLines, showCervical, antagonistUrl, antagonistOpacity, originalUrls, compare, showTags, isolate,
      localOnly, focusUrls, sideGap, prepUrls, crownOpacity, fitHeat, section]);
}
