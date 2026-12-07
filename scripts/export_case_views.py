"""Export the existing segmentation examples and the CAD pilot for GitHub Pages.

Run from the repository on the data server. Geometry work uses the CPU. The
metrics come from the original full-resolution runs, before display reduction.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
import vtk
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import make_result_figures as figures
from dental_ai.geometry import estimate_arch_frame
from dental_ai.io import load_labels, load_mesh

DEST = ROOT / "docs" / "assets" / "cases"
CAD = ROOT.parent / "dental_data" / "elosdent_crown_eval" / "case_001"
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)


def reduced(mesh, face_limit=28000):
    if len(mesh.faces) <= face_limit:
        return mesh.copy()
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.asarray(mesh.vertices), deep=True))
    cells = vtk.vtkCellArray()
    packed = np.column_stack([np.full(len(mesh.faces), 3), mesh.faces]).astype(np.int64)
    cells.SetCells(len(mesh.faces), numpy_to_vtkIdTypeArray(packed.ravel(), deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    decimate = vtk.vtkQuadricDecimation()
    decimate.SetInputData(poly)
    decimate.SetTargetReduction(1 - face_limit / len(mesh.faces))
    decimate.Update()
    out = decimate.GetOutput()
    verts = vtk_to_numpy(out.GetPoints().GetData()).copy()
    faces = vtk_to_numpy(out.GetPolys().GetData()).reshape(-1, 4)[:, 1:].copy()
    return trimesh.Trimesh(verts, faces, process=False)


def write_scene(folder, meta, parts):
    folder.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    specs = []
    for name, mesh, labels in parts:
        spec = {"name": name, "verts": len(mesh.vertices), "faces": len(mesh.faces)}
        buf.write(np.asarray(mesh.vertices, dtype="<f4").tobytes())
        buf.write(np.asarray(mesh.faces, dtype="<u4").tobytes())
        if labels:
            spec["labels"] = list(labels)
            for values in labels.values():
                assert len(values) == len(mesh.vertices)
                buf.write(np.asarray(values, dtype=np.uint8).tobytes())
                buf.write(b"\0" * (-buf.tell() % 4))
        specs.append(spec)
    meta["parts"] = specs
    meta["display_only"] = "Reduced geometry; metrics use the original meshes. Millimetres."
    (folder / "scene.bin").write_bytes(buf.getvalue())
    (folder / "scene.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")


def sampled(mesh, colors):
    points, faces = trimesh.sample.sample_surface(mesh, min(200000, len(mesh.faces) * 6), seed=13)
    return points, np.asarray(colors)[mesh.faces[faces, 0]], mesh.face_normals[faces]


def uniform(mesh, rgb):
    return sampled(mesh, np.tile(rgb, (len(mesh.vertices), 1)))


def frame(parts, center, half, title, phase=0, size=580):
    toward = np.array([np.sin(phase), 0, np.cos(phase)])
    cam = figures.camera(np.array([0, 1, 0]), toward, 52 + 16 * np.cos(phase))
    pixels = figures.render(parts, cam, center, half, size=size, aspect=.73)
    image = Image.new("RGB", (size, pixels.shape[0] + 44), "#0b1426")
    image.paste(Image.fromarray(pixels), (0, 44))
    ImageDraw.Draw(image).text((14, 10), title, fill="#e8eef8", font=FONT)
    return image


def pictures(folder, modes, center, half):
    stills = [frame(parts, center, half, label) for label, parts in modes]
    poster = Image.new("RGB", (sum(im.width for im in stills), stills[0].height), "white")
    for i, image in enumerate(stills):
        poster.paste(image, (i * image.width, 0))
    poster.save(folder / "poster.webp", quality=88)
    frames = []
    frame_count = 16 * len(modes)
    for i in range(frame_count):
        label, parts = modes[(i // 16) % len(modes)]
        frames.append(frame(parts, center, half, label, 2 * np.pi * i / frame_count, size=720))
    frames[0].save(folder / "rotation.webp", save_all=True, append_images=frames[1:],
                   duration=180, loop=0, quality=74, method=4)
    print(folder.name, f"poster and {frame_count}-frame animation exported", flush=True)


def segmentation():
    entries = []
    for index, name in enumerate(("0AAQ6BO3_upper", "09HRNJZ8_lower"), 1):
        patient, jaw = name.rsplit("_", 1)
        source = ROOT / "data/fair_test" / patient / name
        mesh = load_mesh(source.with_suffix(".obj"))
        truth, _ = load_labels(source.with_suffix(".json"))
        prediction, _ = load_labels(ROOT / "runs/merge/pred_fair_test" / patient / (name + ".json"))
        assert len(truth) == len(prediction) == len(mesh.vertices)
        simple = reduced(mesh, 32000)
        nearest = cKDTree(mesh.vertices).query(simple.vertices)[1]
        frame_axes = estimate_arch_frame(mesh, truth, jaw)
        up, right = frame_axes.occlusal, frame_axes.lateral
        basis = np.column_stack([right, up, np.cross(right, up)])
        center = mesh.vertices[truth > 0].mean(axis=0)
        simple.vertices = (simple.vertices - center) @ basis
        labels = {"prediction": prediction[nearest], "truth": truth[nearest]}
        title = "上颌测试例" if jaw == "upper" else "下颌测试例"
        folder = DEST / f"segmentation-{index}"
        meta = {"kind": "segmentation", "title": title, "jaw": jaw,
                "vertex_accuracy": float((prediction == truth).mean()),
                "source": "Same two cases as the existing segmentation figure; saved postprocessed DGCNN predictions from runs/merge/pred_fair_test.",
                "palette": {str(f): figures.label_colors(np.array([f]))[0].tolist() for f in [0, *range(11, 49)]}}
        write_scene(folder, meta, [("scan", simple, labels)])
        modes = [("Input scan", [uniform(simple, figures.PLAIN)]),
                 ("Prediction", [sampled(simple, figures.label_colors(labels['prediction']))]),
                 ("Ground truth", [sampled(simple, figures.label_colors(labels['truth']))])]
        pictures(folder, modes, simple.bounds.mean(axis=0), 38)
        entries.append({"title": title, "src": "assets/cases/" + folder.name})
    (DEST / "segmentation.json").write_text(json.dumps({"cases": entries}, ensure_ascii=False, indent=2) + "\n")


def cad():
    folder = DEST / "cad-26"
    report = json.loads((CAD / "correction_comparison.json").read_text())
    crown = load_mesh(CAD / "cad_crown.stl")
    center = crown.bounds.mean(axis=0)
    # One rigid display transform for every asset; preserve their relative poses.
    basis = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    names = [("context", "upper_scan.stl"), ("antagonist", "antagonist_scan.stl"),
             ("reference", "cad_crown.stl"), ("automatic", "automatic/crown_26.stl"),
             ("label_corrected", "label_corrected/crown_26.stl"),
             ("margin_corrected", "margin_corrected/crown_26.stl")]
    meshes = {}
    for key, path in names:
        mesh = load_mesh(CAD / path)
        if key in ("context", "antagonist"):
            fc = mesh.triangles_center
            indices = np.flatnonzero((fc[:, 0] > -15) & (fc[:, 0] < 32) & (fc[:, 1] > 0) & (fc[:, 1] < 33))
            mesh = mesh.submesh([indices], append=True)
        mesh = reduced(mesh, 24000 if key in ("context", "antagonist") else 14000)
        mesh.vertices = (mesh.vertices - center) @ basis
        meshes[key] = mesh
    write_scene(folder, {"kind": "cad", "title": "CAD 26 号冠 · 三组对照", "unit": "mm",
                         "display_transform": {"center": center.tolist(), "basis": basis.tolist()},
                         "default": "margin_corrected"}, [(k, v, {}) for k, v in meshes.items()])
    colors = {"reference": [51, 195, 209], "automatic": [244, 116, 91],
              "label_corrected": [245, 185, 79], "margin_corrected": [97, 207, 146]}
    context = uniform(meshes['context'], [215, 201, 188])
    mode_names = [("reference", "CAD reference"), ("automatic", "Automatic"),
                  ("label_corrected", "Labels corrected"), ("margin_corrected", "Labels + margin corrected")]
    modes = [(title, [context, uniform(meshes[k], colors[k])]) for k, title in mode_names]
    pictures(folder, modes, np.array([-8, -1, 0]), 27)
    (folder / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    (DEST / "cad.json").write_text(json.dumps({"cases": [{"title": "26 号 CAD 病例", "src": "assets/cases/cad-26"}]}, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    segmentation()
    cad()
