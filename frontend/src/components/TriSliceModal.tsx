import { useCallback, useEffect, useRef, useState } from "react";
import { api, SliceAxisSummary, SliceContours, TriSliceResponse } from "../api";

interface Props {
  caseId: string;
  fdis: number[];
  onClose: () => void;
}

const AXIS_META: { key: "x" | "y" | "z"; title: string; plane: string; hint: string }[] = [
  { key: "x", title: "X 轴剖面", plane: "YZ 平面", hint: "看牙尖高度、边缘嵴、邻接轮廓" },
  { key: "y", title: "Y 轴剖面", plane: "XZ 平面", hint: "看颊舌尖高度、外形高点、穿龈轮廓" },
  { key: "z", title: "Z 轴剖面", plane: "XY 平面", hint: "看轴面凸度、外展隙与邻接接触区" },
];

function drawSlice(canvas: HTMLCanvasElement, slice: SliceContours, boundsMin: number[], boundsMax: number[]) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 320;
  const h = canvas.clientHeight || 320;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#0b1322";
  ctx.fillRect(0, 0, w, h);

  const [uIdx, vIdx] = slice.axis === "x" ? [1, 2] : slice.axis === "y" ? [0, 2] : [0, 1];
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

  // 1 mm 细网格 + 5 mm 粗网格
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

  const drawSegs = (segs: number[][], color: string, width: number, dash: number[] = []) => {
    if (!segs.length) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (const [u1, v1, u2, v2] of segs) {
      ctx.moveTo(toX(u1), toY(v1));
      ctx.lineTo(toX(u2), toY(v2));
    }
    ctx.stroke();
    ctx.restore();
  };

  drawSegs(slice.antagonist, "rgba(148, 163, 184, 0.55)", 1.2, [4, 3]);
  drawSegs(slice.prep, "rgba(233, 220, 203, 0.7)", 1.3, [3, 2]);
  drawSegs(slice.gt, "#ffc857", 2.1);
  drawSegs(slice.pred, "#19d3e6", 2.1);

  // 比例尺（2 mm）
  const barPx = 2 * scale;
  ctx.fillStyle = "rgba(226, 232, 240, 0.75)";
  ctx.fillRect(12, h - 16, barPx, 2);
  ctx.font = "11px monospace";
  ctx.fillText("2 mm", 12 + barPx + 6, h - 12);
}

export function TriSliceModal({ caseId, fdis, onClose }: Props) {
  const [fdi, setFdi] = useState(fdis[0]);
  const [stepMm, setStepMm] = useState(0.05);
  const [data, setData] = useState<TriSliceResponse | null>(null);
  const [coords, setCoords] = useState<{ x: number; y: number; z: number } | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const canvasRefs = useRef<Record<"x" | "y" | "z", HTMLCanvasElement | null>>({ x: null, y: null, z: null });
  const reqSeq = useRef(0);

  // 初始加载：算三轴汇总指标与中心/最差切片
  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setErr(null);
    api
      .triplanarSlices(caseId, fdi, { step: 0.25 })
      .then((res) => {
        if (cancelled) return;
        setData(res);
        setCoords({
          x: res.slices.x.coord_mm,
          y: res.slices.y.coord_mm,
          z: res.slices.z.coord_mm,
        });
      })
      .catch((e) => !cancelled && setErr(String(e)))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [caseId, fdi]);

  const fetchAt = useCallback(
    (next: { x: number; y: number; z: number }) => {
      setCoords(next);
      const seq = ++reqSeq.current;
      api
        .triplanarSlices(caseId, fdi, { ...next, onlyContours: true })
        .then((res) => {
          if (seq !== reqSeq.current) return;
          setData((prev) => (prev ? { ...prev, slices: res.slices } : res));
        })
        .catch(() => {});
    },
    [caseId, fdi],
  );

  // 重绘 3 个 2D 剖面画布
  useEffect(() => {
    if (!data?.summary) return;
    for (const ax of ["x", "y", "z"] as const) {
      const cv = canvasRefs.current[ax];
      if (cv && data.slices[ax]) {
        drawSlice(cv, data.slices[ax], data.summary.bounds_min, data.summary.bounds_max);
      }
    }
  }, [data]);

  const summary = data?.summary;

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
          <button type="button" onClick={onClose} style={{ width: "auto", padding: "4px 12px" }}>
            关闭 ×
          </button>
        </div>

        <div style={{ display: "flex", gap: 16, flexWrap: "wrap", margin: "10px 0", fontSize: 12, color: "#cbd5e1" }}>
          <span><i style={{ display: "inline-block", width: 14, height: 3, background: "#19d3e6", verticalAlign: "middle", marginRight: 5 }} />生成牙冠</span>
          <span><i style={{ display: "inline-block", width: 14, height: 3, background: "#ffc857", verticalAlign: "middle", marginRight: 5 }} />原始牙 / 技师牙冠</span>
          <span><i style={{ display: "inline-block", width: 14, height: 2, borderTop: "2px dashed #e9dccb", verticalAlign: "middle", marginRight: 5 }} />预备体</span>
          <span><i style={{ display: "inline-block", width: 14, height: 2, borderTop: "2px dashed #94a3b8", verticalAlign: "middle", marginRight: 5 }} />对颌牙</span>
          {summary && summary.cusp_max_diff_mm !== null && (
            <span style={{ marginLeft: "auto", color: Math.abs(summary.cusp_max_diff_mm) > 0.3 ? "#fca5a5" : "#86efac" }}>
              牙尖最高点差 ΔZ：{summary.cusp_max_diff_mm >= 0 ? "+" : ""}{summary.cusp_max_diff_mm.toFixed(2)} mm · 顶部 5% 高度差：{summary.cusp_p95_diff_mm! >= 0 ? "+" : ""}{summary.cusp_p95_diff_mm!.toFixed(2)} mm
            </span>
          )}
        </div>

        {loading && <p className="hint">正在计算 XYZ 三轴剖面指标…</p>}
        {err && <p className="error">{err}</p>}

        {summary && coords && data && (
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 12 }}>
            {AXIS_META.map(({ key, title, plane, hint }) => {
              const axSum: SliceAxisSummary = summary.axes[key];
              const sl = data.slices[key];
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
                    min={axSum.min_mm}
                    max={axSum.max_mm}
                    step={stepMm}
                    value={coords[key]}
                    onChange={(e) => fetchAt({ ...coords, [key]: Number(e.target.value) })}
                    style={{ width: "100%", marginTop: 8 }}
                  />
                  <div style={{ display: "flex", justifyContent: "space-between", gap: 6, marginTop: 4 }}>
                    <button
                      type="button"
                      style={{ width: "auto", padding: "2px 8px", fontSize: 11 }}
                      onClick={() => fetchAt({ ...coords, [key]: axSum.center_mm })}
                    >
                      中心 ({axSum.center_mm.toFixed(2)})
                    </button>
                    {axSum.worst_mean_mm !== null && (
                      <button
                        type="button"
                        style={{ width: "auto", padding: "2px 8px", fontSize: 11, borderColor: "#f87171", color: "#fca5a5" }}
                        onClick={() => fetchAt({ ...coords, [key]: axSum.worst_coord_mm })}
                      >
                        最差切片 ({axSum.worst_coord_mm.toFixed(2)} · {axSum.worst_mean_mm.toFixed(2)}mm)
                      </button>
                    )}
                  </div>
                  <div style={{ marginTop: 6, fontSize: 11, color: "#cbd5e1", lineHeight: 1.5 }}>
                    {axSum.mean_mm !== null ? (
                      <>
                        整轴均值：<b>{axSum.mean_mm.toFixed(2)} mm</b>（P95 {axSum.p95_mm?.toFixed(2)}）<br />
                        当前层：{sl.metrics.mean_mm != null ? `均值 ${sl.metrics.mean_mm.toFixed(2)} / 最大 ${sl.metrics.max_mm?.toFixed(2)} mm` : "无重叠轮廓"}
                        {sl.metrics.top_diff_mm != null && ` · 峰高差 ${sl.metrics.top_diff_mm >= 0 ? "+" : ""}${sl.metrics.top_diff_mm.toFixed(2)} mm`}
                      </>
                    ) : (
                      <span>无原始牙真值（仅显示生成轮廓与预备体/对颌）</span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
