import type { MarginMap } from "./editor/margins";

export type Jaw = "upper" | "lower";

export interface MissingTooth {
  fdi: number;
  kind: "space" | "closed" | "free_end";
  mesial: number | null;
  distal: number | null;
  gap_mm: number | null;
  expected_mm: number;
  description: string;
}

export interface GeneratedTooth {
  /** 预备体牙冠：颈缘线以内的预备体表面（result/ 下的文件名），看贴合用 */
  prep_file?: string;
  fdi: number;
  file: string;
  method: string;
  watertight: boolean;
  source?: string;
  scale?: number;
  /** 预备体牙冠 */
  min_thickness_mm?: number;
  blockout_max_mm?: number;
}

export interface NumberingFix {
  applied: boolean;
  changes: { from: number; to: number; vertices: number }[];
  warnings: string[];
}

export interface Report {
  segmenter: string;
  margins?: Record<string, { source: "auto" | "manual"; confidence?: number | null; method?: string | null }>;
  numbering?: NumberingFix | null;
  jaw: Jaw;
  teeth: number[];
  warnings: string[];
  missing: MissingTooth[];
  generated: GeneratedTooth[];
  /** 示例里有原始牙时：原始牙表面到生成牙的距离（牙号 → 统计） */
  comparison?: Record<string, { mean_mm: number; median_mm: number; p95_mm: number; max_mm: number; within_03: number }>;
}

export interface Case {
  id: string;
  jaw: Jaw;
  status: "uploaded" | "queued" | "running" | "done" | "failed";
  created_at: string;
  files: Record<string, string>;
  report: Report | null;
  error: string | null;
  /** 最近一次处理结束的时间，用作结果文件的版本号（避免浏览器缓存旧文件） */
  finished_at?: string;
  label_edits?: { version: number; file: string; created_at: string; changed_vertices: number }[];
  prepared_teeth?: number[];
  /** 只生成这些缺失牙；null / 没有 = 检测到的全部，[] = 只分割 */
  generate_teeth?: number[] | null;
  margin_edits?: { version: number; file: string; created_at: string; teeth: number[] }[];
  /** 从示例病例创建 */
  demo?: { id: string; title: string };
  /** 生成牙的手动调整（牙号 → 4x4 矩阵） */
  adjustments?: Record<string, { matrix: number[]; at: string }>;
}

/** 网页演示用的示例病例（仓库 demo/ 目录） */
export interface Demo {
  id: string;
  title: string;
  description: string;
  jaw: Jaw;
  category?: "segment" | "generate" | "seg_gen";
  available: boolean;
  unavailable_reason?: string | null;
  /** 本地示例（demo/local，不在仓库里） */
  local?: boolean;
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? res.statusText);
  }
  return res.json();
}

export const api = {
  listCases: () => fetch("/api/cases").then((r) => json<Case[]>(r)),
  listDemos: () => fetch("/api/demos").then((r) => json<Demo[]>(r)),
  createDemoCase: (id: string) => fetch(`/api/demos/${id}`, { method: "POST" }).then((r) => json<Case>(r)),
  getCase: (id: string) => fetch(`/api/cases/${id}`).then((r) => json<Case>(r)),
  createCase: (form: FormData) => fetch("/api/cases", { method: "POST", body: form }).then((r) => json<Case>(r)),
  runCase: (id: string) => fetch(`/api/cases/${id}/run`, { method: "POST" }).then((r) => json<Case>(r)),
  resegment: (id: string) => fetch(`/api/cases/${id}/resegment`, { method: "POST" }).then((r) => json<Case>(r)),
  setGenerate: (id: string, teeth: number[] | null) =>
    fetch(`/api/cases/${id}/generate`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ teeth }),
    }).then((r) => json<Case>(r)),
  saveLabels: (id: string, labels: number[]) =>
    fetch(`/api/cases/${id}/labels`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ labels }),
    }).then((r) => json<Case>(r)),
  setPrepared: (id: string, teeth: number[]) =>
    fetch(`/api/cases/${id}/prepared`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ teeth }),
    }).then((r) => json<Case>(r)),
  saveMargins: (id: string, margins: MarginMap) =>
    fetch(`/api/cases/${id}/margins`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ margins }),
    }).then((r) => json<Case>(r)),
  saveTransform: (id: string, fdi: number, matrix: number[]) =>
    fetch(`/api/cases/${id}/generated/${fdi}/transform`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ matrix }),
    }).then((r) => json<Case>(r)),
  exportUrl: (id: string, version?: string) => `/api/cases/${id}/export.stl${version ? `?v=${encodeURIComponent(version)}` : ""}`,
  fileUrl: (id: string, path: string, version?: string) =>
    `/api/cases/${id}/files/${path}${version ? `?v=${encodeURIComponent(version)}` : ""}`,
  splinesegStatus: () => fetch("/api/gpu/splineseg").then((r) => json<SplinesegStatus>(r)),
  releaseSplineseg: () => fetch("/api/gpu/splineseg/release", { method: "POST" }).then((r) => json<SplinesegStatus>(r)),
  triplanarSlices: (
    id: string,
    fdi: number,
    opts?: { x?: number; y?: number; z?: number; step?: number; onlyContours?: boolean },
  ) => {
    const q = new URLSearchParams();
    if (opts?.x !== undefined) q.set("x", String(opts.x));
    if (opts?.y !== undefined) q.set("y", String(opts.y));
    if (opts?.z !== undefined) q.set("z", String(opts.z));
    if (opts?.step !== undefined) q.set("step", String(opts.step));
    if (opts?.onlyContours) q.set("only_contours", "true");
    const qs = q.toString();
    return fetch(`/api/cases/${id}/slices/${fdi}${qs ? `?${qs}` : ""}`).then((r) => json<TriSliceResponse>(r));
  },
};

export interface SplinesegStatus {
  available: boolean;
  loaded: boolean;
  gpu_mb?: number;
  device?: string;
  error?: string;
}

export interface SliceAxisSummary {
  n_slices: number;
  min_mm: number;
  max_mm: number;
  center_mm: number;
  mean_mm: number | null;
  p95_mm: number | null;
  max_mm_err: number | null;
  worst_coord_mm: number;
  worst_mean_mm: number | null;
}

export interface SliceContours {
  axis: "x" | "y" | "z";
  coord_mm: number;
  pred: number[][];
  gt: number[][];
  prep: number[][];
  antagonist: number[][];
  metrics: {
    mean_mm?: number | null;
    p95_mm?: number | null;
    max_mm?: number | null;
    top_diff_mm?: number | null;
  };
}

export interface TriSliceResponse {
  fdi: number;
  has_gt: boolean;
  summary: {
    step_mm: number;
    bounds_min: number[];
    bounds_max: number[];
    cusp_max_diff_mm: number | null;
    cusp_p95_diff_mm: number | null;
    axes: Record<"x" | "y" | "z", SliceAxisSummary>;
  } | null;
  slices: Record<"x" | "y" | "z", SliceContours>;
}
