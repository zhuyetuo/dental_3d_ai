import { useCallback, useEffect, useMemo, useState } from "react";
import { api, Case, Demo, SplinesegStatus } from "./api";
import type { MarginMap } from "./editor/margins";
import { LabelEditor } from "./editor/LabelEditor";
import { GUM, SegCompare, SegEval } from "./editor/labels";
import { Viewer } from "./Viewer";
import { TriSliceModal } from "./components/TriSliceModal";
import type { Compare } from "./three/scene";

const COMPARE_TEXT: Record<Compare, string> = { off: "关", overlay: "叠加", heat: "偏差色图", original: "只看原始牙", side: "并排" };
const COMPARE_NEXT: Record<Compare, Compare> = { off: "overlay", overlay: "side", side: "original", original: "heat", heat: "off" };
const SEG_COMPARE_NEXT: Record<SegCompare, SegCompare> = { pred: "diff", diff: "gt", gt: "pred" };
const SEG_COMPARE_TEXT: Record<SegCompare, string> = { pred: "预测结果", diff: "差异高亮", gt: "原始标注" };

const KIND_TEXT = { space: "有缺隙，可修复", closed: "间隙已关闭", free_end: "游离端缺失" } as const;

// 设计参数（mm），默认值与后端 dental_ai.preferences.DesignPreferences 一致
const PREFERENCE_FIELDS = [
  { key: "contacts_distance", label: "邻接距离", value: -0.03 },
  { key: "occlusion_distance", label: "咬合距离（缺失牙）", value: 0.05 },
  { key: "prep_occlusion_distance", label: "咬合距离（预备体冠）", value: 0.3 },
  { key: "gum_relief", label: "底面到牙龈距离", value: 0.05 },
  { key: "emergence_taper", label: "穿龈收拢比例", value: 0.85 },
  { key: "cement_gap", label: "粘接间隙（预备体冠）", value: 0.03 },
  { key: "crown_thickness", label: "最小冠厚度（预备体冠）", value: 0.5 },
] as const;

export function App() {
  const [cases, setCases] = useState<Case[]>([]);
  const [demos, setDemos] = useState<Demo[]>([]);
  const [current, setCurrent] = useState<Case | null>(null);
  const [cervical, setCervical] = useState<Record<string, number[][]>>();
  const [showCervical, setShowCervical] = useState(true);
  /** 展开的二级面板：示例 id，或 "__uploads"（自己上传的） */
  const [openGroup, setOpenGroup] = useState<string | null>(null);
  const [uploadJaw, setUploadJaw] = useState<"upper" | "lower">("lower");
  const [antagonistOpacity, setAntagonistOpacity] = useState(0.32);
  const [compare, setCompare] = useState<Compare>("off");
  /** 并排对比时原始牙和生成的牙之间的间隔（mm） */
  const [sideGap, setSideGap] = useState(3);
  /** 预备体牙冠：牙冠不透明度、预备体按间隙上色、剖面位置（null = 不剖） */
  const [crownOpacity, setCrownOpacity] = useState(1);
  const [fitHeat, setFitHeat] = useState(false);
  const [section, setSection] = useState<number | null>(null);
  const [showTags, setShowTags] = useState(true);
  const [isolate, setIsolate] = useState(false);
  const [localOnly, setLocalOnly] = useState(false);
  const [showGenerated, setShowGenerated] = useState(true);
  const [segCompare, setSegCompare] = useState<SegCompare>("pred");
  const [segEval, setSegEval] = useState<SegEval | null>(null);
  const [splineGpu, setSplineGpu] = useState<SplinesegStatus | null>(null);
  const [releasingGpu, setReleasingGpu] = useState(false);
  const [showTriSlice, setShowTriSlice] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(() => (typeof window !== "undefined" ? window.innerWidth > 900 : true));
  /** 第 2 步里勾选的、要生成的缺失牙 */
  const [pick, setPick] = useState<Set<number>>(new Set());
  /** 正在提交“生成 / 重新分割”：按钮立刻给反馈，网络慢时也不会重复点 */
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dirty, setDirty] = useState(false);
  const onDirtyChange = useCallback((d: boolean) => setDirty(d), []);
  const refreshGpu = useCallback(() => {
    api.splinesegStatus().then(setSplineGpu).catch(() => {});
  }, []);
  useEffect(() => {
    refreshGpu();
  }, [refreshGpu]);

  async function handleReleaseGpu() {
    setReleasingGpu(true);
    try {
      const res = await api.releaseSplineseg();
      setSplineGpu(res);
    } catch (e) {
      alert(String(e));
    } finally {
      setReleasingGpu(false);
    }
  }
  const version = current?.finished_at;

  // 有未保存的修改时，切换病例或关闭页面前确认
  useEffect(() => {
    if (!dirty) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  function select(c: Case) {
    if (c.id === current?.id) return;
    if (dirty && !window.confirm("当前病例有未保存的标注修改，确定要离开吗？")) return;
    setDirty(false);
    setSegCompare("pred");
    setSegEval(null);
    setCurrent(c);
    // 历史运行列表保持展开：连续点几次运行对比时不用每次重新打开
  }

  async function saveMargins(margins: MarginMap) {
    if (!current) return;
    setCurrent(await api.saveMargins(current.id, margins));
  }

  async function setPrepared(teeth: number[]) {
    if (!current) return;
    await api.setPrepared(current.id, teeth);
    setDirty(false);
    setCurrent(await api.runCase(current.id));
    refresh();
  }

  async function saveTransform(fdi: number, matrix: number[]) {
    if (!current) return;
    setCurrent(await api.saveTransform(current.id, fdi, matrix));
  }

  async function saveLabels(labels: number[]) {
    if (!current) return;
    await api.saveLabels(current.id, labels);
    setDirty(false);
    setCurrent(await api.runCase(current.id));
    refresh();
  }

  // 换病例或重新计算后，勾选状态跟着结果走：指定过就用指定的，否则是检测到的全部缺失牙
  useEffect(() => {
    const r = current?.report;
    if (!r) return setPick(new Set());
    const chosen = current?.generate_teeth;
    setPick(new Set(chosen ?? r.missing.filter((m) => m.kind !== "closed").map((m) => m.fdi)));
  }, [current?.id, current?.finished_at]);

  async function generateSelected() {
    if (!current) return;
    if (dirty && !window.confirm("当前病例有未保存的标注修改，重新生成会丢掉这些修改，确定吗？")) return;
    setError(null);
    setBusy(true);
    try {
      await api.setGenerate(current.id, [...pick].sort());
      setDirty(false);
      setCurrent(await api.runCase(current.id));
      refresh();
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  }

  async function resegment() {
    if (!current) return;
    if ((dirty || current.label_edits?.length) && !window.confirm("重新自动分割会丢掉人工修正的牙号（历史版本仍保留），确定吗？")) return;
    setError(null);
    setBusy(true);
    try {
      setDirty(false);
      setCurrent(await api.resegment(current.id));
      refresh();
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  }

  const refresh = () => api.listCases().then(setCases).catch((e) => setError(String(e)));
  useEffect(() => {
    refresh();
    api.listDemos().then(setDemos).catch(() => setDemos([]));
  }, []);

  async function openDemo(d: Demo) {
    if (dirty && !window.confirm("当前病例有未保存的标注修改，确定要离开吗？")) return;
    setError(null);
    try {
      setDirty(false);
      setCurrent(await api.createDemoCase(d.id));
      refresh(); // 新的运行出现在展开的历史列表里，列表不收起
    } catch (err) {
      setError(String(err));
    }
  }

  // 任务运行中时轮询状态；生产环境可以换成 WebSocket 推送
  useEffect(() => {
    if (!current || !["queued", "running"].includes(current.status)) return;
    // 上一次返回后再发下一次：网络慢时请求不会越堆越多
    let stopped = false;
    const timer = setTimeout(async () => {
      try {
        const c = await api.getCase(current.id);
        if (stopped) return;
        setCurrent(c);
        if (!["queued", "running"].includes(c.status)) refresh();
      } catch {
        if (!stopped) setCurrent({ ...current }); // 出错了过一会儿再试
      }
    }, 1500);
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [current]);

  useEffect(() => {
    setCervical(undefined);
    if (current?.status !== "done") return;
    fetch(api.fileUrl(current.id, "result/cervical_lines.json", current.finished_at))
      .then((r) => r.json())
      .then(setCervical)
      .catch(() => setCervical(undefined));
  }, [current?.id, current?.status, current?.finished_at]);

  async function upload(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setError(null);
    const raw = new FormData(e.currentTarget);
    const jaw = String(raw.get("jaw") || "lower") as "upper" | "lower";
    const upperFile = raw.get("upper_mesh");
    const lowerFile = raw.get("lower_mesh");
    if (!(upperFile instanceof File) || upperFile.size === 0 || !(lowerFile instanceof File) || lowerFile.size === 0) {
      setError("请同时上传上颌和下颌口扫网格（STL/PLY/OBJ）");
      return;
    }
    const prepText = String(raw.get("prepared") || "").trim();
    const prepNums = prepText
      .replace(/，/g, ",")
      .split(/[\s,]+/)
      .filter(Boolean)
      .map(Number);
    if (prepNums.length === 0 || prepNums.some((n) => !Number.isInteger(n))) {
      setError("请填写要生成的预备体牙号（FDI），如 46 或 16");
      return;
    }
    const validFdi = (n: number) =>
      jaw === "upper"
        ? (n >= 11 && n <= 18) || (n >= 21 && n <= 28)
        : (n >= 31 && n <= 38) || (n >= 41 && n <= 48);
    const bad = prepNums.filter((n) => !validFdi(n));
    if (bad.length > 0) {
      setError(`牙号 ${bad.join(", ")} 不属于${jaw === "upper" ? "上颌 (11-18, 21-28)" : "下颌 (31-38, 41-48)"}`);
      return;
    }
    const form = new FormData();
    form.set("jaw", jaw);
    form.set("mesh", jaw === "upper" ? upperFile : lowerFile);
    form.set("antagonist", jaw === "upper" ? lowerFile : upperFile);
    form.set("prepared", prepNums.join(","));
    form.set("generate", raw.get("gen_missing") ? "auto" : "none");
    const labelsFile = raw.get("labels");
    if (labelsFile instanceof File && labelsFile.size > 0) {
      form.set("labels", labelsFile);
    }
    const prefs: Record<string, number> = {};
    for (const { key } of PREFERENCE_FIELDS) {
      prefs[key] = Number(raw.get(key));
    }
    form.set("preferences", JSON.stringify(prefs));
    try {
      const c = await api.createCase(form);
      setCurrent(await api.runCase(c.id));
      setOpenGroup("__uploads");
      refresh();
    } catch (err) {
      setError(String(err));
    }
  }

  const generatedUrls = useMemo(
    () =>
      current?.status === "done" ? current.report!.generated.map((g) => api.fileUrl(current.id, `result/${g.file}`, version)) : [],
    [current?.id, current?.status, version],
  );

  const originalUrls = useMemo(
    () =>
      current
        ? Object.entries(current.files)
            .filter(([key]) => key.startsWith("original_"))
            .map(([, name]) => api.fileUrl(current.id, name))
        : [],
    [current?.id],
  );
  const prepUrls = useMemo(
    () =>
      current?.status === "done"
        ? current.report!.generated.filter((g) => g.prep_file).map((g) => api.fileUrl(current.id, `result/${g.prep_file}`, version))
        : [],
    [current?.id, current?.status, version],
  );
  const fitView = fitHeat && crownOpacity < 1;
  const report = current?.report;
  const running = current ? ["queued", "running"].includes(current.status) : false;
  return (
    <div className={`layout${sidebarOpen ? "" : " collapsed"}`}>
      <aside>
        <h1 style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: 8 }}>
          <span>
            Dental <b>3D</b> AI
            <small>口扫 → 分割 → 缺牙检测 → 牙冠设计</small>
          </span>
          <button
            type="button"
            className="sidebar-collapse-btn"
            onClick={() => {
              setSidebarOpen(false);
              setOpenGroup(null);
            }}
            title="收起左侧栏，全屏查看 3D 模型"
          >
            收起 ◀
          </button>
        </h1>
        {splineGpu?.available && (
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, margin: "0 0 10px" }}>
            <span className="hint" style={{ margin: 0, fontSize: 12 }}>
              分割服务显存：{splineGpu.loaded ? `已占用${splineGpu.gpu_mb ? ` ${splineGpu.gpu_mb} MB` : ""}` : "已释放 (0 MB)"}
            </span>
            <button
              type="button"
              onClick={handleReleaseGpu}
              disabled={releasingGpu || !splineGpu.loaded}
              title="主动释放 TeethSplineSeg（port 8002）占用的 GPU 显存，腾出显存用于训练；下次分割时自动重新加载"
              style={{ padding: "3px 8px", fontSize: 12, width: "auto" }}
            >
              {releasingGpu ? "释放中…" : splineGpu.loaded ? "释放分割显存" : "已释放"}
            </button>
          </div>
        )}
        <a
          href="/compare.html"
          target="_blank"
          rel="noreferrer"
          className="compare-link"
          title="固定病例 / 实际病例 / 最好 / 最差：真牙冠、现网生成、对照版本并排，提前算好，打开就能看"
          style={{ display: "block", margin: "0 0 10px", padding: "7px 10px", borderRadius: 6, background: "#e3eff5", color: "#2f6f8f", fontWeight: 600, textDecoration: "none" }}
        >
          牙冠效果对比（真牙冠 / 现网 / 对照）→
        </a>
        {(
          [
            { key: "segment", title: "分割示例", defaultOpen: false },
            { key: "generate", title: "生成示例", defaultOpen: false },
            { key: "seg_gen", title: "分割 + 生成示例", defaultOpen: false },
          ] as const
        ).map((sec) => {
          const items = demos.filter((d) => (d.category ?? "generate") === sec.key);
          if (items.length === 0) return null;
          return (
            <details key={sec.key} open={sec.defaultOpen} className="fold">
              <summary>{sec.title}</summary>
              <ul className="demos">
                {items.map((d) => {
                  const runs = cases.filter((c) => c.demo?.id === d.id).length;
                  return (
                    <li key={d.id} className={openGroup === d.id ? "open" : ""}>
                      <button type="button" disabled={!d.available} onClick={() => setOpenGroup(openGroup === d.id ? null : d.id)} title={d.description}>
                        {d.title}
                        {runs > 0 && <em>{runs}</em>}
                      </button>
                      <small>{d.available ? d.description : d.unavailable_reason}</small>
                    </li>
                  );
                })}
              </ul>
            </details>
          );
        })}

        <details className="fold upload">
          <summary>用户上传数据（分割 + 生成）</summary>
          <form onSubmit={upload}>
            <p className="note" style={{ marginTop: 0, marginBottom: 10 }}>
              请上传咬合对齐的<b>上颌 + 下颌</b>口扫（含预备体），并指定要生成牙冠的预备体牙号，系统自动完成分割、颈缘线检测与牙冠生成。
            </p>
            <label>
              上颌口扫网格 (STL/PLY/OBJ) *
              <input type="file" name="upper_mesh" accept=".stl,.ply,.obj" required />
            </label>
            <label>
              下颌口扫网格 (STL/PLY/OBJ) *
              <input type="file" name="lower_mesh" accept=".stl,.ply,.obj" required />
            </label>
            <label>
              预备体所在颌位 *
              <select name="jaw" value={uploadJaw} onChange={(e) => setUploadJaw(e.target.value as "upper" | "lower")}>
                <option value="lower">下颌（牙号 31–38, 41–48）</option>
                <option value="upper">上颌（牙号 11–18, 21–28）</option>
              </select>
            </label>
            <label>
              要生成的预备体牙号（FDI）*
              <input
                type="text"
                name="prepared"
                required
                placeholder={uploadJaw === "upper" ? "如 16 或 15,16（上颌 11–28）" : "如 46 或 45,46（下颌 31–48）"}
              />
            </label>
            <label className="inline" style={{ marginBottom: 10 }}>
              <input type="checkbox" name="gen_missing" />
              同时生成自动检测到的缺失牙
            </label>
            <details className="adv">
              <summary>高级选项（标签 / 设计参数）</summary>
              <label>
                已有标签 JSON（可选，不传则自动分割）
                <input type="file" name="labels" accept=".json" />
              </label>
              <fieldset>
                <legend>设计参数 (mm)</legend>
                {PREFERENCE_FIELDS.map((f) => (
                  <label key={f.key} className="pref">
                    {f.label}
                    <input type="number" name={f.key} step="0.01" defaultValue={f.value} />
                  </label>
                ))}
              </fieldset>
            </details>
            <button type="submit">上传并分割生成</button>
          </form>
          {cases.some((c) => !c.demo) && (
            <ul className="demos" style={{ marginTop: 8 }}>
              <li className={openGroup === "__uploads" ? "open" : ""}>
                <button type="button" onClick={() => setOpenGroup(openGroup === "__uploads" ? null : "__uploads")}>
                  我上传的口扫记录
                  <em>{cases.filter((c) => !c.demo).length}</em>
                </button>
                <small>查看自己上传并处理过的病例</small>
              </li>
            </ul>
          )}
        </details>
        {error && <p className="error">{error}</p>}
        <p className="note">示例数据：Teeth3DS（CC BY-NC-ND 4.0），仅用于非商业演示</p>


        {current && (
          <section>
            <h2>结果</h2>
            <p>状态：{current.status}</p>
            {current.error && <p className="error">{current.error}</p>}
            {report && (
              <>
                <div className="steps">
                  <div className="step">
                    <h3><i>1</i>分割</h3>
                    <p>
                      识别到 {report.teeth.length} 颗牙 ·{" "}
                      {report.segmenter === "manual" ? "人工修正" : report.segmenter === "label_file" ? "上传的标签" : `模型 ${report.segmenter}`}
                    </p>
                    <p className="note">要改：上方工具栏 改牙号 / 画笔 / 拆牙，改完点“保存并重新计算”。</p>
                    <button type="button" className="ghost" disabled={busy || running} onClick={resegment}>
                      {busy ? "提交中…" : running ? "处理中…" : "重新自动分割"}
                    </button>
                  </div>
                  <div className="step">
                    <h3><i>2</i>生成牙</h3>
                    {report.missing.length === 0 ? (
                      <p>没有检测到缺失牙</p>
                    ) : (
                      <ul className="pick">
                        {report.missing.map((m) => (
                          <li key={m.fdi}>
                            <label className="inline">
                              <input
                                type="checkbox"
                                disabled={m.kind === "closed"}
                                checked={pick.has(m.fdi)}
                                onChange={(e) => {
                                  const next = new Set(pick);
                                  if (e.target.checked) next.add(m.fdi);
                                  else next.delete(m.fdi);
                                  setPick(next);
                                }}
                              />
                              {m.description}
                              <small>
                                {KIND_TEXT[m.kind]}
                                {report.generated.some((g) => g.fdi === m.fdi) && " · 已生成"}
                              </small>
                            </label>
                          </li>
                        ))}
                      </ul>
                    )}
                    <button type="button" disabled={report.missing.length === 0 || busy || running} onClick={generateSelected}>
                      {busy ? "提交中…" : running ? "处理中…" : pick.size > 0 ? `生成选中的牙（${pick.size}）` : "不生成（清除生成的牙）"}
                    </button>
                  </div>
                </div>
                {report.generated.length > 0 && (
                  <p className="generated-list">
                    生成的牙：
                    {report.generated.map((g) => (
                      <b key={g.fdi}>{g.fdi}</b>
                    ))}
                  </p>
                )}
                <ul className="legend">
                  {report.generated.length > 0 && <li><i style={{ background: "#19d3e6" }} />生成的牙（牙上有标签）</li>}
                  {originalUrls.length > 0 && <li><i style={{ background: "#ffc857" }} />原始牙</li>}
                  {current.files.antagonist && <li><i style={{ background: "#d5dde8" }} />对颌</li>}
                </ul>
                <p>识别到的牙齿：{report.teeth.join(", ")}</p>
                <p>
                  分割来源：{report.segmenter === "manual" ? "人工修正" : report.segmenter}
                  {current.label_edits?.length ? `（已修正 ${current.label_edits.length} 次）` : ""}
                </p>
                {report.margins && Object.keys(report.margins).length > 0 && (
                  <>
                    <h3>颈缘线</h3>
                    <ul>
                      {Object.entries(report.margins).map(([fdi, m]) => {
                        // 人工编辑保存后不用重新计算，报告里的来源可能还是上一次的“自动”
                        const manual = m.source === "manual" || current.margin_edits?.some((e) => e.teeth.includes(Number(fdi)));
                        return (
                          <li key={fdi}>
                            {fdi}：{manual ? "人工编辑" : `自动检测，置信度 ${m.confidence?.toFixed(2) ?? "-"}`}
                          </li>
                        );
                      })}
                    </ul>
                    <a href={api.fileUrl(current.id, current.files.margins ?? "result/margins.json", version)} download>
                      下载颈缘线（JSON）
                    </a>
                  </>
                )}
                {report.numbering?.applied && (
                  <p>
                    自动纠正编号：
                    {report.numbering.changes.map((c) => `${c.from}→${c.to}`).join("，")}
                    （请在编辑器中确认）
                  </p>
                )}
                <h3>缺失牙</h3>
                <ul>
                  {report.missing.map((m) => (
                    <li key={m.fdi}>
                      {m.description}：{KIND_TEXT[m.kind]}
                      {m.gap_mm != null && `，缺隙 ${m.gap_mm.toFixed(1)} mm / 期望 ${m.expected_mm} mm`}
                    </li>
                  ))}
                  {report.missing.length === 0 && <li>无</li>}
                </ul>
                <h3>生成</h3>
                <ul>
                  {report.generated.map((g) => (
                    <li key={g.fdi}>
                      {g.fdi}：{g.method === "prep_crown" ? "预备体牙冠" : "缺失牙"}（{g.source}
                      {g.min_thickness_mm != null && `，最小厚度 ${g.min_thickness_mm} mm`}）{g.watertight ? "" : " ⚠ 非封闭"}
                      {current.adjustments?.[String(g.fdi)] && "（已手动调整）"} ·{" "}
                      <a href={api.fileUrl(current.id, `result/${g.file}`, version)} download>
                        下载 STL
                      </a>
                    </li>
                  ))}
                </ul>
                {report.generated.length > 1 && (
                  <p>
                    <a href={api.exportUrl(current.id, version)} download>
                      下载全部（合并成一个 STL）
                    </a>
                  </p>
                )}
                {report.warnings.length > 0 && (
                  <>
                    <h3>警告</h3>
                    <ul className="error">
                      {report.warnings.map((w) => (
                        <li key={w}>{w}</li>
                      ))}
                    </ul>
                  </>
                )}
                {current.files.gt_labels && (
                  <>
                    <h3>分割对比（vs 原始标注）</h3>
                    <label>
                      视图模式
                      <select value={segCompare} onChange={(e) => setSegCompare(e.target.value as SegCompare)}>
                        <option value="pred">预测结果</option>
                        <option value="diff">差异高亮（定位错分/漏分/误分）</option>
                        <option value="gt">原始标注（Ground Truth）</option>
                      </select>
                    </label>
                    {segCompare === "diff" && (
                      <ul className="legend">
                        <li><i style={{ background: "#fa3830" }} />牙号标错（边界串号 / 错号）</li>
                        <li><i style={{ background: "#ff9500" }} />漏分 FN（真牙标成牙龈）</li>
                        <li><i style={{ background: "#bf5af2" }} />误分 FP（牙龈多标成牙）</li>
                        <li><i style={{ background: "#8fc7a8" }} />预测正确</li>
                      </ul>
                    )}
                    {segEval && (
                      <>
                        <p className="hint">
                          总准确率 {(segEval.overallAcc * 100).toFixed(1)}% · 牙齿准确率 {(segEval.toothAcc * 100).toFixed(1)}% · mIoU {(segEval.meanIoU * 100).toFixed(1)}% · mDice {(segEval.meanDice * 100).toFixed(1)}%
                        </p>
                        <table className="compare">
                          <thead>
                            <tr><th>牙号</th><th>IoU</th><th>漏分</th><th>误分</th><th>主要混淆</th></tr>
                          </thead>
                          <tbody>
                            {segEval.perTooth.map((t) => (
                              <tr key={t.fdi}>
                                <td>{t.fdi}</td>
                                <td>{(t.iou * 100).toFixed(1)}%</td>
                                <td>{t.fn}</td>
                                <td>{t.fp}</td>
                                <td>{t.topConfusion === null ? "-" : t.topConfusion === GUM ? "牙龈" : t.topConfusion}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </>
                    )}
                  </>
                )}
                <label className="inline">
                  <input type="checkbox" checked={showCervical} onChange={(e) => setShowCervical(e.target.checked)} />
                  显示牙颈线
                </label>
                {report.generated.length > 0 && (
                  <>
                    <label className="inline">
                      <input
                        type="checkbox"
                        checked={!showGenerated}
                        onChange={(e) => {
                          const hide = e.target.checked;
                          setShowGenerated(!hide);
                          if (hide) setIsolate(false);
                        }}
                      />
                      隐藏生成牙冠（查看原始口扫 / 预备体）
                    </label>
                    <label className="inline">
                      <input type="checkbox" checked={showTags} onChange={(e) => setShowTags(e.target.checked)} />
                      显示“生成 牙号”标签
                    </label>
                    <label className="inline">
                      <input
                        type="checkbox"
                        checked={localOnly}
                        onChange={(e) => {
                          const on = e.target.checked;
                          setLocalOnly(on);
                          if (on) setIsolate(false);
                        }}
                      />
                      局部输入视图（预备体 + 左右邻牙 + 对颌邻牙）
                    </label>
                    <label className="inline">
                      <input
                        type="checkbox"
                        checked={isolate}
                        onChange={(e) => {
                          const on = e.target.checked;
                          setIsolate(on);
                          if (on) setLocalOnly(false);
                        }}
                      />
                      只看生成的牙（隐藏牙弓和对颌）
                    </label>
                  </>
                )}
                {compare === "heat" && (
                  <ul className="legend">
                    <li><i style={{ background: "#3ddc97" }} />偏差 ≤ 0.2 mm</li>
                    <li><i style={{ background: "#ffdb4d" }} />0.5 mm</li>
                    <li><i style={{ background: "#f24038" }} />≥ 1 mm</li>
                    <li><i style={{ background: "#737f94" }} />封底部分（原始牙没有）</li>
                  </ul>
                )}
                {report.comparison && Object.keys(report.comparison).length > 0 && (
                  <table className="compare">
                    <thead>
                      <tr><th>牙号</th><th>平均</th><th>中位数</th><th>95%</th><th>最大</th><th>0.3 mm 内</th></tr>
                    </thead>
                    <tbody>
                      {Object.entries(report.comparison).map(([fdi, c]) => (
                        <tr key={fdi}>
                          <td>{fdi}</td><td>{c.mean_mm.toFixed(2)}</td><td>{c.median_mm.toFixed(2)}</td>
                          <td>{c.p95_mm.toFixed(2)}</td><td>{c.max_mm.toFixed(2)}</td><td>{Math.round(c.within_03 * 100)}%</td>
                        </tr>
                      ))}
                    </tbody>
                    <caption>原始牙表面到生成牙的距离（mm）</caption>
                  </table>
                )}
                {originalUrls.length > 0 && (
                  <label className="inline">
                    和原始牙对比
                    <select value={compare} onChange={(e) => setCompare(e.target.value as Compare)}>
                      <option value="off">不对比</option>
                      <option value="overlay">叠加原始牙（金色半透明）</option>
                      <option value="side">并排：原始牙挪到旁边（只留这两颗牙）</option>
                      <option value="original">只看原始牙（藏起生成的牙）</option>
                      <option value="heat">偏差色图（生成的牙按偏差上色）</option>
                    </select>
                  </label>
                )}
                {prepUrls.length > 0 && (
                  <fieldset className="fit">
                    <legend>预备体贴合</legend>
                    <label className="inline">
                      牙冠不透明度 {Math.round(crownOpacity * 100)}%
                      <input type="range" min={0.15} max={1} step={0.05} value={crownOpacity} onChange={(e) => setCrownOpacity(Number(e.target.value))} />
                    </label>
                    <label className="inline">
                      <input type="checkbox" checked={fitHeat} onChange={(e) => setFitHeat(e.target.checked)} />
                      预备体按到生成牙冠的间隙上色
                    </label>
                    {fitHeat && (
                      <ul className="legend">
                        <li><i style={{ background: "#3ddc97" }} />间隙 ≤ 0.1 mm</li>
                        <li><i style={{ background: "#ffdb4d" }} />0.3 mm</li>
                        <li><i style={{ background: "#f24038" }} />≥ 0.5 mm（贴不上 / 有缝）</li>
                      </ul>
                    )}
                    <label className="inline">
                      <input type="checkbox" checked={section !== null} onChange={(e) => setSection(e.target.checked ? 0 : null)} />
                      剖面（垂直于视线切开，看粘接间隙、冠厚度、颈缘对接）
                    </label>
                    {section !== null && (
                      <label className="inline">
                        剖切位置
                        <input type="range" min={-0.9} max={0.9} step={0.05} value={section} onChange={(e) => setSection(Number(e.target.value))} />
                      </label>
                    )}
                    <p className="note">剖面按当前视角切；转了视角后拖一下剖切位置就按新方向切。</p>
                  </fieldset>
                )}
                {originalUrls.length > 0 && compare === "side" && (
                  <label className="inline">
                    并排间隔 {sideGap} mm
                    <input type="range" min={0} max={15} step={1} value={sideGap} onChange={(e) => setSideGap(Number(e.target.value))} />
                  </label>
                )}
                {current.files.antagonist && (
                  <label className="inline">
                    对颌
                    <select value={antagonistOpacity} onChange={(e) => setAntagonistOpacity(Number(e.target.value))}>
                      <option value={0}>隐藏</option>
                      <option value={0.32}>半透明</option>
                      <option value={1}>不透明（看对颌的凹凸面）</option>
                    </select>
                  </label>
                )}
              </>
            )}
          </section>
        )}
      </aside>
      {openGroup &&
        (() => {
          const demo = demos.find((d) => d.id === openGroup);
          const runs = cases.filter((c) => (demo ? c.demo?.id === demo.id : !c.demo));
          if (current && !runs.some((c) => c.id === current.id) && (demo ? current.demo?.id === demo.id : !current.demo)) runs.unshift(current);
          const STATUS: Record<string, string> = { uploaded: "已上传", queued: "排队中", running: "处理中", done: "完成", failed: "失败" };
          return (
            <div className="flyout">
              <header>
                <b>{demo ? demo.title : "我上传的口扫"}</b>
                <button type="button" onClick={() => setOpenGroup(null)} aria-label="关闭">
                  ×
                </button>
              </header>
              {demo && (
                <button type="button" className="run" onClick={() => openDemo(demo)}>
                  新建一次运行
                </button>
              )}
              <h3>{runs.length > 0 ? `历史运行（${runs.length}）` : "还没有运行过"}</h3>
              <ul className="cases">
                {runs.map((c) => (
                  <li key={c.id} className={c.id === current?.id ? "active" : ""} onClick={() => select(c)}>
                    <span>{new Date(c.created_at).toLocaleString()}</span>
                    <i className={`st ${c.status}`}>{STATUS[c.status] ?? c.status}</i>
                  </li>
                ))}
              </ul>
            </div>
          );
        })()}
      <main>
        {!sidebarOpen && (
          <button
            type="button"
            className="sidebar-expand-btn"
            onClick={() => setSidebarOpen(true)}
            title="展开左侧病例与控制栏"
          >
            ☰ 菜单
          </button>
        )}
        {current?.status === "done" ? (
          <LabelEditor
            key={current.id}
            plyUrl={api.fileUrl(current.id, "result/segmentation.ply", version)}
            labelsUrl={api.fileUrl(current.id, "result/labels.json", version)}
            gtLabelsUrl={current.files.gt_labels ? api.fileUrl(current.id, current.files.gt_labels) : undefined}
            segCompare={segCompare}
            onSegEval={setSegEval}
            jaw={current.jaw}
            onSave={saveLabels}
            onDirtyChange={onDirtyChange}
            marginsUrl={
              current.files.margins
                ? api.fileUrl(current.id, current.files.margins)
                : api.fileUrl(current.id, "result/margins.json", version)
            }
            prepared={current.prepared_teeth ?? []}
            onSaveMargins={saveMargins}
            onSetPrepared={setPrepared}
            onSaveTransform={saveTransform}
            generatedUrls={showGenerated ? generatedUrls : []}
            focusUrls={generatedUrls}
            localOnly={localOnly}
            cervicalLines={cervical}
            showCervical={showCervical}
            antagonistUrl={current.files.antagonist ? api.fileUrl(current.id, current.files.antagonist) : undefined}
            antagonistOpacity={antagonistOpacity}
            originalUrls={originalUrls}
            compare={compare}
            sideGap={sideGap}
            prepUrls={prepUrls}
            crownOpacity={crownOpacity}
            fitHeat={fitHeat}
            section={section}
            showTags={showTags}
            isolate={isolate}
          />
        ) : (
          <Viewer meshUrl={current ? api.fileUrl(current.id, current.files.mesh) : undefined} />
        )}
        {current?.status === "done" && report && (report.generated.length > 0 || Boolean(current.files.gt_labels)) && (
          <div className="viewbar" role="toolbar" aria-label="显示选项">
            {current.files.gt_labels && (
              <button
                type="button"
                className={segCompare !== "pred" ? "on" : ""}
                onClick={() => setSegCompare(SEG_COMPARE_NEXT[segCompare])}
                title="点一下依次切换：预测结果 / 差异高亮（红=错号、橙=漏分、紫=误分）/ 原始标注"
              >
                分割对比：{SEG_COMPARE_TEXT[segCompare]}
              </button>
            )}
            {report.generated.length > 0 && (
              <>
            <button type="button" className={showTags ? "on" : ""} onClick={() => setShowTags(!showTags)} title="牙上的“生成 牙号”标签">
              牙号标签：{showTags ? "显示" : "隐藏"}
            </button>
            {current.files.antagonist && (
              <button
                type="button"
                className={antagonistOpacity > 0 ? "on" : ""}
                onClick={() => setAntagonistOpacity(antagonistOpacity === 0 ? 0.32 : antagonistOpacity < 1 ? 1 : 0)}
                title="点一下在 隐藏 / 半透明 / 不透明 之间切换"
              >
                对颌：{antagonistOpacity === 0 ? "隐藏" : antagonistOpacity < 1 ? "半透明" : "不透明"}
              </button>
            )}
            <button
              type="button"
              className={localOnly ? "on" : ""}
              onClick={() => {
                const on = !localOnly;
                setLocalOnly(on);
                if (on) setIsolate(false);
              }}
              title="只显示输入给牙冠生成模型的局部数据：预备体、左右邻牙与对颌邻牙"
            >
              局部输入：{localOnly ? "开" : "关"}
            </button>
            <button
              type="button"
              className={!showGenerated ? "on" : ""}
              onClick={() => {
                const hide = showGenerated;
                setShowGenerated(!hide);
                if (hide) setIsolate(false);
              }}
              title="隐藏生成的牙冠，直接查看原始口扫和预备体"
            >
              生成牙：{showGenerated ? "显示" : "隐藏"}
            </button>
            <button
              type="button"
              className={isolate ? "on" : ""}
              onClick={() => {
                const on = !isolate;
                setIsolate(on);
                if (on) setLocalOnly(false);
              }}
              title="隐藏牙弓和对颌，只留生成的牙"
            >
              只看生成牙：{isolate ? "开" : "关"}
            </button>
            {prepUrls.length > 0 && (
              <button
                type="button"
                className={fitView ? "on" : ""}
                onClick={() => {
                  setFitHeat(!fitView);
                  setCrownOpacity(fitView ? 1 : 0.4);
                }}
                title="牙冠变半透明、预备体按间隙上色：看牙冠和预备体贴得怎么样"
              >
                看贴合：{fitView ? "开" : "关"}
              </button>
            )}
            {prepUrls.length > 0 && (
              <button
                type="button"
                className={section !== null ? "on" : ""}
                onClick={() => setSection(section === null ? 0 : null)}
                title="垂直于视线把牙冠和预备体切开（左侧可以拖剖切位置）"
              >
                剖面：{section === null ? "关" : "开"}
              </button>
            )}
            {originalUrls.length > 0 && (
              <button
                type="button"
                className={compare !== "off" ? "on" : ""}
                onClick={() => setCompare(COMPARE_NEXT[compare])}
                title="点一下依次切换：不对比 / 叠加 / 并排 / 只看原始牙 / 偏差色图。并排时转了视角，再切一次就按新的屏幕方向排开"
              >
                对比原始牙：{COMPARE_TEXT[compare]}
              </button>
            )}
            <button
              type="button"
              className={showTriSlice ? "on" : ""}
              onClick={() => setShowTriSlice(true)}
              title="打开 XYZ 三轴 CT 式 2D 剖面对比（0.01~0.1 mm 步长，对比牙尖高度与邻接轮廓）"
            >
              三轴 CT 剖面
            </button>
              </>
            )}
          </div>
        )}
      </main>
      {showTriSlice && current && report && report.generated.length > 0 && (
        <TriSliceModal
          caseId={current.id}
          fdis={report.generated.map((g) => g.fdi)}
          generatedFiles={Object.fromEntries(report.generated.map((g) => [g.fdi, { file: g.file, prepFile: g.prep_file }]))}
          originalFiles={Object.fromEntries(
            Object.entries(current.files)
              .filter(([k]) => k.startsWith("original_"))
              .map(([k, v]) => [Number(k.replace("original_", "")), v]),
          )}
          antagonistFile={current.files.antagonist}
          version={version}
          onClose={() => setShowTriSlice(false)}
        />
      )}
    </div>
  );
}
