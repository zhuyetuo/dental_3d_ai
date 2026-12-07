"""Bite2Text 参赛方案（Ali5hadman/Bite2Text-odin2026）的 TSGCNet 分割，跑在真实缺牙评估用的颌上。

输入：data/bite_splineseg/<jaw>/<pid>/<pid>_<jaw>.obj 列出的颌（和 TeethSplineSeg 评估同一批）。
TSGCNet 用原始口扫朝向训练，所以从 Bite2Text.zip 读原始 STL 分割；导出的 OBJ 和原始 STL 顶点、面一一对应
（只差一个刚体变换），标签直接按顶点下标写进 <out>/pred/<pid>_<jaw>.json（FDI，eval_real_missing --pred-dir 读）。

    .venv/bin/python scripts/gpu/tsgcnet_bite_predict.py --out runs/tsgcnet_bite
"""
import argparse
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/bite2text_odin"))
from bite2text import config  # noqa: E402
from bite2text.segmentation import segment_faces  # noqa: E402


def face_to_vertex(mesh: trimesh.Trimesh, face_labels: np.ndarray) -> np.ndarray:
    """每个顶点取相邻面里最多的标签。"""
    n = len(mesh.vertices)
    f = np.asarray(mesh.faces).ravel()
    lab = np.repeat(face_labels, 3)
    votes = np.zeros((n, config.NUM_CLASSES), np.int32)
    np.add.at(votes, (f, lab), 1)
    return votes.argmax(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=Path.home() / "zyt/dental_data/Bite2Text.zip")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/bite_splineseg")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    pred = a.out / "pred"
    pred.mkdir(parents=True, exist_ok=True)
    mesh_link = a.out / "mesh"
    if not mesh_link.exists():
        mesh_link.symlink_to(a.data_dir.resolve())
    z = zipfile.ZipFile(a.zip)
    jobs = [(p.name, jaw) for jaw in ("upper", "lower") for p in sorted((a.data_dir / jaw).iterdir()) if p.is_dir()]
    t0, done, bad = time.time(), 0, 0
    for i, (pid, jaw) in enumerate(jobs, 1):
        dst = pred / f"{pid}_{jaw}.json"
        if dst.exists():
            continue
        try:
            with tempfile.NamedTemporaryFile(suffix=".stl") as tmp:
                tmp.write(z.read(f"{pid}/ios/ios_{jaw}.stl"))
                tmp.flush()
                mesh = trimesh.load(tmp.name)
            obj = a.data_dir / jaw / pid / f"{pid}_{jaw}.obj"
            n_obj = sum(1 for line in open(obj) if line.startswith("v "))
            assert n_obj == len(mesh.vertices), f"顶点数对不上 {n_obj} vs {len(mesh.vertices)}"
            fl = segment_faces(mesh, jaw, device=a.device)
            vl = face_to_vertex(mesh, fl)
            fdi = np.asarray(config.LABEL_TO_FDI[jaw])[vl]
            dst.write_text(json.dumps({"id_patient": pid, "jaw": jaw, "labels": fdi.tolist()}))
            done += 1
        except Exception as exc:  # 单个颌失败不影响其他
            bad += 1
            print(f"{pid}_{jaw} 失败：{type(exc).__name__}: {exc}"[:200], flush=True)
        if i % 20 == 0:
            print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f} s", flush=True)
    print(f"TSGC_DONE 新分割 {done}，失败 {bad}，共 {len(jobs)} 个颌，{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
