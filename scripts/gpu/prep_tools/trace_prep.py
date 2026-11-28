"""在 worker 里重跑一个病例（不写回病例目录），记录预备体牙冠每一步之后外表面的尖棱 / 翻折数，找毛刺是哪一步出来的。
    python trace_prep.py <case_id>"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/app")
from app import storage  # noqa: E402
from app.worker import _margin_overrides, build_segmenter  # noqa: E402
from dental_ai.generation import prep_crown as pc  # noqa: E402
from dental_ai.generation.learned import make_generator  # noqa: E402
from dental_ai.io import load_mesh  # noqa: E402
from dental_ai.pipeline import run  # noqa: E402
from dental_ai.preferences import DesignPreferences  # noqa: E402


def stats(m, tag):
    fn = m.face_normals
    adj = m.face_adjacency
    dot = (fn[adj[:, 0]] * fn[adj[:, 1]]).sum(1)
    print(f"   {tag:28s} 夹角>90° {int((dot < 0).sum()):5d}   >120° {int((dot < -0.5).sum()):5d}", flush=True)


def wrap(name):
    orig = getattr(pc, name)

    def f(outer, *a, **k):
        stats(outer, f"{name} 之前")
        r = orig(outer, *a, **k)
        stats(outer, f"{name} 之后")
        return r

    setattr(pc, name, f)


for n in ("_morph_outer", "adjust_occlusion", "adjust_contacts"):
    wrap(n)

cid = sys.argv[1]
case = storage.load_case(cid)
files = case["files"]
prefs = DesignPreferences.from_dict(case.get("preferences"))
out = Path("/tmp/trace_out") / cid
out.mkdir(parents=True, exist_ok=True)
rep = run(load_mesh(storage.case_path(cid, files["mesh"])), case["jaw"], build_segmenter(case), out,
          generator=make_generator(template_dir=os.environ.get("TEMPLATE_DIR"), preferences=prefs),
          antagonist=load_mesh(storage.case_path(cid, files["antagonist"])) if files.get("antagonist") else None,
          preferences=prefs, fix_numbering=os.environ.get("NUMBERING_FIX", "1") != "0",
          prepared_teeth=case.get("prepared_teeth", []), margin_overrides=_margin_overrides(case), generate_teeth=case.get("generate_teeth"))
import trimesh  # noqa: E402

for g in rep.get("generated", []):
    m = trimesh.load(out / g["file"], process=False)
    m.merge_vertices()
    stats(m, f"最终实体 {g['fdi']}")
    print("   可打印", g.get("printable"), "重建", g.get("rebuild"))
    print("   邻接", g.get("contacts_mm"), "最薄", g.get("min_thickness_mm"), "补厚前最薄", g.get("min_thickness_before_mm"), "咬合磨掉", g.get("occlusal_reduction_mm"), "抬高", g.get("occlusal_lift_mm"), "警告", rep.get("warnings"))
print("TRACE_DONE")
