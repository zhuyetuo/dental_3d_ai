"""长训监控：盯一个训练日志 + 存档，定期在真实病例小子集上跑完整出冠流程、打分、出对比图，写成一个静态进度页。

    python scripts/gpu/prep_tools/train_watch.py --name voxel_plus \\
        --log runs/train_voxel_plus.log --ckpt models/generation/voxel_crown_plus.last.pt \\
        --baseline runs/real/live1205 --n 20 --interval 20

进度页：runs/watch/index.html（所有任务）、runs/watch/<name>/index.html。
局域网看：python3 -m http.server 8090 --directory runs/watch  → http://<GPU 机局域网 IP>:8090/

每个新存档：复制到 runs/watch/<name>/ckpt/，用它出 n 例真实 16 号牙冠（PREP_VOXEL_MODEL 换成这个存档，其余同线上），
和 --baseline（线上同一批病例）成对打分，再出 2 例多角度 + 剖面对比图。
报警（页面顶部红条）：日志里 NaN / Traceback；最近 loss 比之前高 50% 以上；验证集连续 --patience 次没创新低；
真实病例剖面误差中位比线上差 0.01 mm 以上；生成时体素路没走通（退回了别的生成器）。
"""
from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.home() / "zyt/dental_3d_ai"
DATA = Path.home() / "zyt/dental_data/crownfusion/CrownFusion"
PY = str(ROOT / ".venv/bin/python")
KEYS = [("sec_mm", "剖面误差 mm", False), ("sil_iou", "轮廓 IoU", True), ("cd_mm", "表面距离 mm", False),
        ("detail_corr", "咬合细节相关", True)]


def parse_log(p: Path):
    its, eps, alerts = [], [], []
    if not p.exists():
        return its, eps, ["日志还没有"]
    txt = p.read_text(errors="replace")
    if "Traceback" in txt:
        alerts.append("日志里有 Traceback（训练可能崩了）")
    for ln in txt.splitlines():
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            d = json.loads(ln)
        except ValueError:
            continue
        if any(isinstance(v, float) and not math.isfinite(v) for v in d.values()):
            alerts.append(f"出现 NaN/Inf：{ln[:120]}")
        if "it" in d:
            its.append(d)
        elif "epoch" in d:
            eps.append(d)
    if len(its) >= 20:
        loss_k = next((k for k in ("cd", "rec", "fm", "bce") if k in its[-1]), "bce")
        a = [x.get(loss_k) for x in its if isinstance(x.get(loss_k), (int, float))]
        if len(a) >= 20:
            old = sorted(a[-20:-10])[5]
            new = sorted(a[-10:])[5]
            if new > 1.5 * old:
                alerts.append(f"最近 {loss_k} 比前一段高 50% 以上（{old:.4f} → {new:.4f}），可能发散")
    return its, eps, alerts


def run(cmd, env, log):
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(map(str, cmd))}\n")
        f.flush()
        return subprocess.call(list(map(str, cmd)), env=env, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT / "ml")


def live_env():
    env = dict(os.environ)
    out = subprocess.check_output(["bash", "-c", "source /tmp/env_live.sh >/dev/null; env -0"], cwd=ROOT)
    for kv in out.split(b"\0"):
        if b"=" in kv:
            k, v = kv.split(b"=", 1)
            env[k.decode()] = v.decode()
    return env


def eval_ckpt(a, wd: Path, tag: str, ck: Path) -> dict:
    env = live_env()
    env[a.model_env] = str(ck)
    env["EVAL_GPU"] = "0"  # 打分别抢训练的显存
    runs = wd / "runs"
    gen_dir = runs / tag
    log = wd / "eval.log"
    shards = []
    for k in range(a.shards):
        cmd = [PY, "-m", "dental_ai.eval_real_crown", "gen", "--data", DATA, "--split", "test", "--n", a.n,
               "--out", gen_dir, "--shard", f"{k}/{a.shards}"]
        f = open(log, "a")
        shards.append(subprocess.Popen(list(map(str, cmd)), env=env, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT / "ml"))
    for p in shards:
        p.wait()
    base = Path(a.baseline).resolve()
    cmp_dir = wd / "cmp" / tag
    run([PY, "-m", "dental_ai.eval_real_crown", "score", "--data", DATA, "--runs", base, gen_dir.resolve(), "--out", cmp_dir,
         "--workers", "8"], env, log)
    res = {"tag": tag, "time": time.strftime("%m-%d %H:%M")}
    try:
        rb = {x["case"]: x for x in json.loads((cmp_dir / f"rows_{base.name}.json").read_text()) if x.get("ok")}
        rn = {x["case"]: x for x in json.loads((cmp_dir / f"rows_{tag}.json").read_text()) if x.get("ok")}
    except (OSError, ValueError):
        res["error"] = "打分失败，见 eval.log"
        return res
    common = sorted(set(rb) & set(rn))
    res["n"] = len(common)
    res["printable"] = sum(bool(rn[c].get("printable")) for c in common)
    res["printable_base"] = sum(bool(rb[c].get("printable")) for c in common)
    res["voxel_ok"] = sum("voxel:" in str(rn[c].get("source")) for c in common)
    for k, _, hi in KEYS:
        v = [(rn[c][k], rb[c][k]) for c in common if rn[c].get(k) is not None and rb[c].get(k) is not None]
        if not v:
            continue
        import numpy as np

        arr = np.array(v, float)
        d = arr[:, 0] - arr[:, 1]
        res[k] = float(np.median(arr[:, 0]))
        res[k + "_base"] = float(np.median(arr[:, 1]))
        res[k + "_win"] = int(((d > 0.005) if hi else (d < -0.005)).sum())
        res[k + "_lose"] = int(((d < -0.005) if hi else (d > 0.005)).sum())
    figs = common[: a.fig_cases]
    if figs:
        run([PY, "-m", "dental_ai.eval_real_crown", "fig", "--data", DATA, "--runs", base, gen_dir.resolve(),
             "--cases", *figs, "--out", wd / "fig" / tag], env, log)
        res["figs"] = [f"fig/{tag}/{c}.png" for c in figs if (wd / "fig" / tag / f"{c}.png").exists()]
    return res


SVG_W, SVG_H = 560, 220


def svg_lines(series: list[tuple[str, list[tuple[float, float]], str]], title: str, ylabel: str) -> str:
    pts = [p for _, s, _ in series for p in s if p[1] is not None and math.isfinite(p[1])]
    if not pts:
        return f"<figure><figcaption>{html.escape(title)}</figcaption><p class=muted>还没有数据</p></figure>"
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    ys = sorted(p[1] for p in pts)
    y0, y1 = ys[0], ys[min(len(ys) - 1, int(len(ys) * 0.98))]  # 去掉开头的大值
    if y1 <= y0:
        y1 = y0 + 1e-6
    if x1 <= x0:
        x1 = x0 + 1
    L, R, T, B = 52, 10, 10, 26
    sx = lambda x: L + (x - x0) / (x1 - x0) * (SVG_W - L - R)  # noqa: E731
    sy = lambda y: T + (1 - (min(y, y1) - y0) / (y1 - y0)) * (SVG_H - T - B)  # noqa: E731
    g = [f'<svg viewBox="0 0 {SVG_W} {SVG_H}" role="img">']
    for i in range(5):
        yv = y0 + (y1 - y0) * i / 4
        g.append(f'<line x1="{L}" x2="{SVG_W - R}" y1="{sy(yv):.1f}" y2="{sy(yv):.1f}" class=grid />'
                 f'<text x="{L - 6}" y="{sy(yv) + 4:.1f}" class=tick text-anchor=end>{yv:.4g}</text>')
    g.append(f'<text x="{L}" y="{SVG_H - 6}" class=tick>{x0:.4g}</text><text x="{SVG_W - R}" y="{SVG_H - 6}" class=tick text-anchor=end>{x1:.4g} {ylabel}</text>')
    leg = []
    for name, s, cls in series:
        s = [p for p in s if p[1] is not None and math.isfinite(p[1])]
        if not s:
            continue
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(s))
        g.append(f'<path d="{d}" class="ln {cls}" />')
        if len(s) <= 40:
            g += [f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" class="dot {cls}" />' for x, y in s]
        leg.append(f'<span class="lg {cls}">{html.escape(name)}</span>')
    g.append("</svg>")
    return f"<figure><figcaption>{html.escape(title)} {''.join(leg)}</figcaption>{''.join(g)}</figure>"


CSS = """
:root{--bg:#f6f7f5;--card:#fff;--fg:#1d2420;--mut:#6b746e;--line:#dfe3df;--a:#2f6f5e;--b:#c0683a;--c:#5367a8;--bad:#b3261e;--ok:#2e7d32}
@media (prefers-color-scheme:dark){:root{--bg:#141816;--card:#1d2220;--fg:#e4e9e5;--mut:#98a29b;--line:#2f3633;--a:#6fc2a8;--b:#e59a6b;--c:#94a6e6;--bad:#ff8a80;--ok:#81c784}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 "Noto Sans SC","Microsoft YaHei",system-ui,sans-serif}
main{max-width:1200px;margin:0 auto;padding:20px 24px 60px}
h1{font-size:22px;margin:4px 0}h2{font-size:17px;margin:26px 0 8px}
.muted{color:var(--mut)}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.alert{background:color-mix(in srgb,var(--bad) 14%,var(--card));border-color:var(--bad);color:var(--fg);margin:10px 0}
.okbar{border-color:var(--ok)}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:14px}
figure{margin:0}figcaption{font-weight:600;margin-bottom:4px}svg{width:100%;height:auto}
.grid{stroke:var(--line)}.tick{fill:var(--mut);font-size:11px}
.ln{fill:none;stroke-width:2}.ln.a{stroke:var(--a)}.ln.b{stroke:var(--b);stroke-dasharray:5 4}.ln.c{stroke:var(--c)}
.dot.a{fill:var(--a)}.dot.b{fill:var(--b)}.dot.c{fill:var(--c)}
.lg{font-weight:400;font-size:12px;margin-left:10px}.lg:before{content:"";display:inline-block;width:14px;height:3px;margin-right:4px;vertical-align:middle;background:currentColor}
.lg.a{color:var(--a)}.lg.b{color:var(--b)}.lg.c{color:var(--c)}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}
.win{color:var(--ok)}.lose{color:var(--bad)}.scroll{overflow-x:auto}
img.fig{width:100%;min-width:900px;border-radius:8px;border:1px solid var(--line);background:#fff}
img.zoom{cursor:zoom-in}
.lb{position:fixed;inset:0;background:rgba(10,12,11,.88);overflow:auto;z-index:50;display:none}.lb.on{display:block}
.lb img{display:block;margin:20px auto;background:#fff;cursor:zoom-in;max-width:none}.lb img.x2{cursor:zoom-out}
.lb .close{position:fixed;top:10px;right:18px;color:#fff;font-size:28px;cursor:pointer;z-index:51}
.thumbs{display:flex;flex-wrap:wrap;gap:8px}.th{margin:0}.th img{height:150px;border-radius:6px;border:1px solid var(--line);background:#fff}
"""


LIGHTBOX = """<div class=lb id=lb><span class=close title="关闭">×</span><img id=lbimg alt="放大"></div>
<script>
(function(){
  var lb=document.getElementById('lb'), im=document.getElementById('lbimg');
  function close(){lb.classList.remove('on');im.classList.remove('x2');im.style.width='';}
  document.addEventListener('click',function(e){
    var t=e.target;
    if(t.classList&&t.classList.contains('zoom')){im.src=t.dataset.full||t.src;im.style.width='';im.classList.remove('x2');lb.classList.add('on');lb.scrollTo(0,0);e.preventDefault();return;}
    if(t===im){
      var on=!im.classList.contains('x2'), w=im.naturalWidth, fx=(e.offsetX/im.clientWidth), fy=(e.offsetY/im.clientHeight);
      im.classList.toggle('x2',on); im.style.width=on?(2*w)+'px':'';
      if(on){lb.scrollLeft=fx*im.clientWidth-lb.clientWidth/2; lb.scrollTop=20+fy*im.clientHeight-lb.clientHeight/2;}
      return;
    }
    if(lb.classList.contains('on')&&(t===lb||t.classList.contains('close')))close();
  });
  document.addEventListener('keydown',function(e){if(e.key==='Escape')close();});
  setInterval(function(){if(!lb.classList.contains('on'))location.reload();},300000);
})();
</script>"""


def vis_html(vis) -> str:
    ok = [v for v in vis if v.get("ok")]
    if not ok:
        return ""
    last = ok[-1]
    thumbs = "".join(f"<figure class=th><img class=zoom src='vis/thumb_{v['tag']}.png' data-full='vis/{v['tag']}.png' "
                     f"loading=lazy alt='第 {v['epoch']} 轮'></figure>" for v in ok[-24:])
    older = " · ".join(f"<a href='vis/{v['tag']}.png'>第 {v['epoch']} 轮</a>" for v in reversed(ok[:-1]))
    v3 = [v for v in ok if v.get("has3d")]
    link3d = (f"<p><a class=btn3d href='vis/viewer3d.html?d={v3[-1]['tag']}' target=_blank>打开 3D 查看（第 {v3[-1]['epoch']} 轮，可旋转 / 缩放 / 切开）</a></p>"
              if v3 else "")
    return (f"<h2>效果图 · 第 {last['epoch']} 轮（固定对照 4 颗 + 本次随机 4 颗 + 当前最差 2 颗：编码再解码 vs 真牙冠）</h2>"
            f"{link3d}<p class=muted>点图片放大到原尺寸，再点一下放大 2 倍；Esc 或点空白处关闭。</p>"
            f"<div class='card scroll'><img class='fig zoom' src='vis/{last['tag']}.png' alt='效果图'></div>"
            f"<h2>演变（同一颗牙，咬合面 + 纵剖面，按轮次）</h2><div class=thumbs>{thumbs}</div>"
            + (f"<p class=muted>以前的效果图：{older}</p>" if older else ""))


def page(a, its, eps, evals, alerts, state, vis=()) -> str:
    skip = {"epoch", "it", "min", "minutes", "lr", "gate", "nan"}
    loss_k = [k for k, v in (its[-1].items() if its else []) if k not in skip and isinstance(v, (int, float))][:3]
    per_ep = max((x["it"] for x in its), default=0) + 200
    it_x = lambda x: x["epoch"] - 1 + x["it"] / per_ep  # noqa: E731
    charts = []
    for k in loss_k:
        charts.append(svg_lines([(k, [(it_x(x), x.get(k)) for x in its], "a")], f"训练 {k}（每 200 步）", "轮"))
    vk = sorted({k for e in eps for k, v in e.items() if k.startswith("val_") and isinstance(v, (int, float)) and not k.endswith("_bad")})
    base = [(e["epoch"], e.get("baseline_voxel_cd")) for e in eps if e.get("baseline_voxel_cd") is not None]
    for k in vk:
        ser = [(k, [(e["epoch"], e.get(k)) for e in eps if e.get(k) is not None], "a")]
        if base and k in ("val_sample_cd", "val_recon_cd"):
            ser.append(("线上体素模型", base, "b"))
        charts.append(svg_lines(ser, f"验证 {k}", "轮"))
    good = [e for e in evals if "error" not in e and e.get("n")]
    for k, label, _ in KEYS:
        if any(k in e for e in good):
            charts.append(svg_lines([("这次训练", [(i, e.get(k)) for i, e in enumerate(good)], "a"),
                                     ("线上", [(i, e.get(k + "_base")) for i, e in enumerate(good)], "b")],
                                    f"真实病例 {label}（中位）", "次评测"))
    rows = []
    for e in reversed(evals):
        if "error" in e:
            rows.append(f"<tr><td>{e['tag']}</td><td colspan=6 class=lose>{html.escape(e['error'])}</td></tr>")
            continue
        cells = []
        for k, _, hi in KEYS:
            if k in e:
                cells.append(f"<td>{e[k]:.3f} <span class=muted>/ {e[k + '_base']:.3f}</span> "
                             f"<span class=win>+{e[k + '_win']}</span> <span class=lose>−{e[k + '_lose']}</span></td>")
            else:
                cells.append("<td>–</td>")
        rows.append(f"<tr><td>{e['tag']} <span class=muted>{e['time']}</span></td><td>{e.get('n', 0)}</td>"
                    f"<td>{e.get('printable', 0)} / {e.get('printable_base', 0)}</td><td>{e.get('voxel_ok', 0)}</td>{''.join(cells)}</tr>")
    head = "".join(f"<th>{label}<br><span class=muted>本 / 线上 · 好 差</span></th>" for _, label, _ in KEYS)
    table = (f"<div class='card scroll'><table><tr><th>存档</th><th>例数</th><th>可打印<br><span class=muted>本 / 线上</span></th>"
             f"<th>体素路走通</th>{head}</tr>{''.join(rows)}</table></div>") if rows else "<p class=muted>还没有评测</p>"
    figs = ""
    if good and good[-1].get("figs"):
        figs = "<h2>最新存档 vs 线上 vs 技师（多角度 + 剖面）</h2>" + "".join(
            f"<p><img class=fig src='{f}' loading=lazy alt='对比图'></p>" for f in good[-1]["figs"])
    al = "".join(f"<div class='card alert'>⚠ {html.escape(x)}</div>" for x in alerts) or "<div class='card okbar'>没有报警</div>"
    real_sec = "" if a.ckpt == "none" else "<h2>真实病例（CrownFusion 测试集 16 号，完整出冠流程，和线上同一批病例成对比）</h2>" + table
    last_ep = eps[-1] if eps else {}
    last_it = its[-1] if its else {}
    return f"""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>训练监控 · {html.escape(a.name)}</title><style>{CSS}</style><main>
<p class=muted><a href="../index.html">← 所有训练</a></p>
<h1>{html.escape(a.title or a.name)}</h1>
<p class=muted>状态：{html.escape(state)} · 进度 第 {last_it.get('epoch', '–')} 轮 第 {last_it.get('it', '–')} 步 · 已练 {last_it.get('min', last_ep.get('minutes', '–'))} 分钟 · 页面更新 {time.strftime('%m-%d %H:%M')}（每 5 分钟自动刷新）</p>
{al}
{vis_html(vis)}
{real_sec}
<h2>曲线</h2><div class=grid2>{''.join(charts)}</div>
{figs}
<h2>说明</h2><div class=card><p>每出一个新存档就复制一份到 ckpt/，用它出 {a.n} 个候选病例的牙冠（其余设置同线上），和线上成对打分。
“好 / 差”= 这个存档比线上好 / 差 0.005 以上的病例数。报警条件：NaN、Traceback、loss 涨 50%、验证集连续 {a.patience} 次没创新低、
真实病例剖面误差中位比线上差 0.01 mm 以上、体素路没走通。</p></div>
</main>{LIGHTBOX}</html>"""


def index_page(root: Path):
    items = []
    for d in sorted(root.iterdir()):
        s = d / "status.json"
        if not s.exists():
            continue
        st = json.loads(s.read_text())
        al = f"<span class=lose>⚠ {len(st['alerts'])} 条报警</span>" if st["alerts"] else "<span class=win>正常</span>"
        items.append(f"<tr><td><a href='{d.name}/index.html'>{html.escape(st.get('title') or d.name)}</a></td><td>{html.escape(st['state'])}</td>"
                     f"<td>{al}</td><td>{st.get('n_evals', 0)}</td><td>{st['updated']}</td></tr>")
    (root / "index.html").write_text(f"""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<meta http-equiv=refresh content=300><title>训练监控</title><style>{CSS}</style><main><h1>训练监控</h1>
<div class='card scroll'><table><tr><th>训练</th><th>状态</th><th>报警</th><th>真实病例评测次数</th><th>更新</th></tr>{''.join(items)}</table></div></main></html>""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--log", required=True)
    ap.add_argument("--ckpt", required=True, help="训练每轮覆盖写的存档（如 *.last.pt），变了就评测")
    ap.add_argument("--baseline", required=True, help="线上在同一批病例上的 eval_real_crown gen 结果目录")
    ap.add_argument("--model-env", default="PREP_VOXEL_MODEL")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--fig-cases", type=int, default=2)
    ap.add_argument("--interval", type=float, default=20, help="分钟")
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--min-gap", type=float, default=0, help="两次真实病例评测至少隔几小时（长训用）")
    ap.add_argument("--vis-ckpt", default="", help="出效果图用的存档（如 *.last.pt），变了且隔够 --vis-gap 小时就出图")
    ap.add_argument("--vis-script", default="", help="效果图脚本：<script> <ckpt> <out.png> --thumb <thumb.png>")
    ap.add_argument("--vis-gap", type=float, default=2.0)
    ap.add_argument("--done-marker", default="DONE")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    root = ROOT / "runs/watch"
    wd = root / a.name
    (wd / "ckpt").mkdir(parents=True, exist_ok=True)
    sfile = wd / "evals.json"
    evals = json.loads(sfile.read_text()) if sfile.exists() else []
    seen = {e.get("mtime") for e in evals}
    vfile = wd / "vis.json"
    vis = json.loads(vfile.read_text()) if vfile.exists() else []
    vis_seen = {v.get("mtime") for v in vis}
    log, ck = ROOT / a.log, ROOT / a.ckpt
    while True:
        its, eps, alerts = parse_log(log)
        txt = log.read_text(errors="replace") if log.exists() else ""
        finished = a.done_marker in txt
        state = "已结束" if finished else ("训练中" if its or eps else "等待开始")
        last_eval = max((e.get("t_eval", 0) for e in evals), default=0)
        due = (time.time() - last_eval) > a.min_gap * 3600 or finished
        if a.ckpt != "none" and ck.exists() and ck.stat().st_mtime not in seen and due:
            time.sleep(30)  # 等写完
            mt = ck.stat().st_mtime
            ep = (eps[-1]["epoch"] if eps else 0)
            tag = f"ep{ep:03d}_{time.strftime('%m%d_%H%M')}"
            dst = wd / "ckpt" / f"{tag}.pt"
            shutil.copy2(ck, dst)
            r = eval_ckpt(a, wd, tag, dst)
            r["mtime"] = mt
            r["t_eval"] = time.time()
            evals.append(r)
            seen.add(mt)
            sfile.write_text(json.dumps(evals, ensure_ascii=False, indent=1))
            continue  # 评测可能很久，回头重新读日志
        vck = ROOT / a.vis_ckpt if a.vis_ckpt else None
        last_vis = max((v.get("t", 0) for v in vis), default=0)
        if (vck and a.vis_script and vck.exists() and vck.stat().st_mtime not in vis_seen
                and ((time.time() - last_vis) > a.vis_gap * 3600 or finished)):
            time.sleep(20)  # 等写完
            mt = vck.stat().st_mtime
            ep = (eps[-1]["epoch"] if eps else 0)
            tag = f"ep{ep:03d}_{time.strftime('%m%d_%H%M')}"
            tmp = wd / "vis" / "_tmp.pt"
            tmp.parent.mkdir(exist_ok=True)
            shutil.copy2(vck, tmp)
            env = dict(os.environ, PYTHONPATH=str(ROOT / "ml"))
            rc = subprocess.call([PY, str(ROOT / a.vis_script), str(tmp), str(wd / "vis" / f"{tag}.png"),
                                  "--thumb", str(wd / "vis" / f"thumb_{tag}.png")], env=env, cwd=ROOT,
                                 stdout=open(wd / "vis.log", "a"), stderr=subprocess.STDOUT)
            tmp.unlink(missing_ok=True)
            vis.append({"tag": tag, "epoch": ep, "t": time.time(), "mtime": mt, "ok": rc == 0,
                        "has3d": (wd / "vis" / f"{tag}_3d" / "cases.json").exists()})
            vis_seen.add(mt)
            vfile.write_text(json.dumps(vis, ensure_ascii=False, indent=1))
        # 报警：验证集停滞、真实病例变差、体素路没走通
        vk = next((k for k in ("val_cd_l2", "val_cd", "val_sample_cd", "val_recon_cd") if any(k in e for e in eps)), None)
        if vk and len(eps) > a.patience:
            v = [e[vk] for e in eps if e.get(vk) is not None]
            if len(v) > a.patience and min(v[-a.patience:]) >= min(v[:-a.patience]):
                alerts.append(f"验证 {vk} 连续 {a.patience} 轮没创新低（最好 {min(v):.4f}）")
        good = [e for e in evals if e.get("n")]
        if good:
            g = good[-1]
            if g.get("sec_mm") is not None and g["sec_mm"] > g["sec_mm_base"] + 0.01:
                alerts.append(f"最新存档真实病例剖面误差中位 {g['sec_mm']:.3f} 比线上 {g['sec_mm_base']:.3f} 差")
            if g.get("voxel_ok", 0) < g["n"]:
                alerts.append(f"最新评测只有 {g['voxel_ok']}/{g['n']} 例走通体素路（可能显存不够退回了别的生成器）")
            if g.get("printable", 0) < g.get("printable_base", 0):
                alerts.append(f"可打印 {g['printable']}/{g['n']} 少于线上 {g['printable_base']}")
        (wd / "index.html").write_text(page(a, its, eps, evals, alerts, state, vis))
        (wd / "status.json").write_text(json.dumps({"title": a.title or a.name, "state": state, "alerts": alerts,
                                                   "n_evals": len(good), "updated": time.strftime("%m-%d %H:%M")}, ensure_ascii=False))
        index_page(root)
        if a.once or (finished and not (a.ckpt != "none" and ck.exists() and ck.stat().st_mtime not in seen)):
            break
        time.sleep(a.interval * 60)


if __name__ == "__main__":
    sys.exit(main())
