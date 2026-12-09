"""Native 3MF (Core Spec 1.2.3 & Bambu Studio Multi-Color AMS) Exporter."""

from __future__ import annotations

import html
import io
import json
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

CONTENT_TYPES_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml" />
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml" />
</Types>
"""

BAMBU_CONTENT_TYPES_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml" />
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml" />
  <Default Extension="png" ContentType="image/png" />
  <Default Extension="config" ContentType="application/octet-stream" />
  <Default Extension="json" ContentType="application/json" />
  <Default Extension="xml" ContentType="application/xml" />
</Types>
"""

RELS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" />
</Relationships>
"""

MODEL_RELS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/Objects/object_1.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" />
</Relationships>
"""


def _normalize_color_rgba_hex(color_hex: str, default: str = "#E8C088FF") -> tuple[str, str]:
    """Return (#RRGGBB, #RRGGBBFF) uppercase hex strings."""
    raw = (color_hex or "").strip().upper()
    if not raw.startswith("#"):
        raw = "#" + raw
    hex_digits = raw[1:]
    if len(hex_digits) == 3 and all(c in "0123456789ABCDEF" for c in hex_digits):
        hex_digits = "".join(c * 2 for c in hex_digits)
    if len(hex_digits) == 6 and all(c in "0123456789ABCDEF" for c in hex_digits):
        return f"#{hex_digits}", f"#{hex_digits}FF"
    if len(hex_digits) == 8 and all(c in "0123456789ABCDEF" for c in hex_digits):
        return f"#{hex_digits[:6]}", f"#{hex_digits}"
    return default[:7], default


def export_mesh_to_3mf(
    mesh: trimesh.Trimesh,
    out_path: Path | str,
    model_name: str = "Studio3DModel",
    center_on_plate_mm: tuple[float, float] = (128.0, 128.0),
) -> str:
    """Export a Trimesh object as a Bambu Studio / OrcaSlicer ready millimeter .3mf archive."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    work = mesh.copy()
    verts = np.asarray(work.vertices, dtype=np.float64)
    faces = np.asarray(work.faces, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        raise ValueError("3MF dışa aktarımı için geçerli üçgen geometri bulunamadı.")

    # Ensure positive Z alignment on plate
    min_z = float(verts[:, 2].min())
    if abs(min_z) > 1e-5:
        verts = verts.copy()
        verts[:, 2] -= min_z

    safe_name = html.escape(model_name or "Studio3DModel", quote=True)
    cx, cy = float(center_on_plate_mm[0]), float(center_on_plate_mm[1])

    buf = io.StringIO()
    buf.write('<?xml version="1.0" encoding="UTF-8"?>\n')
    buf.write(
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
    )
    buf.write('  <metadata name="Application">3D Uretim Studyosu</metadata>\n')
    buf.write(f'  <metadata name="Title">{safe_name}</metadata>\n')
    buf.write("  <resources>\n")
    buf.write(f'    <object id="1" name="{safe_name}" type="model">\n')
    buf.write("      <mesh>\n")
    buf.write("        <vertices>\n")
    buf.write(
        "\n".join(
            f'          <vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}" />'
            for x, y, z in verts
        )
    )
    buf.write("\n        </vertices>\n")
    buf.write("        <triangles>\n")
    buf.write(
        "\n".join(
            f'          <triangle v1="{v1}" v2="{v2}" v3="{v3}" />'
            for v1, v2, v3 in faces
        )
    )
    buf.write("\n        </triangles>\n")
    buf.write("      </mesh>\n")
    buf.write("    </object>\n")
    buf.write("  </resources>\n")
    buf.write("  <build>\n")
    buf.write(
        f'    <item objectid="1" transform="1 0 0 0 1 0 0 0 1 {cx:.2f} {cy:.2f} 0" />\n'
    )
    buf.write("  </build>\n")
    buf.write("</model>\n")

    model_xml = buf.getvalue().encode("utf-8")

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("[Content_Types].xml", CONTENT_TYPES_XML.encode("utf-8"))
        zf.writestr("_rels/.rels", RELS_XML.encode("utf-8"))
        zf.writestr("3D/3dmodel.model", model_xml)

    # Validate reloadability
    reloaded = trimesh.load(out, force="mesh")
    if isinstance(reloaded, trimesh.Scene):
        geoms = [g for g in reloaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise RuntimeError("Üretilen .3mf dosyası doğrulanamadı.")
    elif not isinstance(reloaded, trimesh.Trimesh) or len(reloaded.faces) == 0:
        raise RuntimeError("Üretilen .3mf dosyası geçerli mesh içermiyor.")

    return str(out)


def export_bambu_multicolor_3mf(
    parts: list[dict[str, Any]],
    out_path: Path | str,
    assembly_name: str = "Studio3DAssembly",
    description: str = "Multi-color Bambu Studio AMS 3D model",
    layer_height: float = 0.16,
    center_on_plate_mm: tuple[float, float] = (128.0, 128.0),
) -> str:
    """Export multiple named Trimesh parts as a native Bambu Studio / OrcaSlicer multi-extruder .3mf."""
    if not parts:
        raise ValueError("Çok parçalı .3MF dışa aktarımı için en az 1 parça gerekli.")

    if len(parts) == 1:
        single_mesh = parts[0]["mesh"]
        single_name = str(parts[0].get("name") or assembly_name)
        return export_mesh_to_3mf(
            single_mesh,
            out_path=out_path,
            model_name=single_name,
            center_on_plate_mm=center_on_plate_mm,
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    prepared: list[dict[str, Any]] = []
    global_min = np.array([float("inf"), float("inf"), float("inf")], dtype=np.float64)
    global_max = np.array([-float("inf"), -float("inf"), -float("inf")], dtype=np.float64)

    for idx, part in enumerate(parts):
        mesh = part["mesh"]
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(f"Parça {idx} geçerli bir Trimesh değil.")
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        if len(verts) == 0 or len(faces) == 0:
            raise ValueError(f"Parça '{part.get('name', idx)}' boş geometri içeriyor.")

        global_min = np.minimum(global_min, verts.min(axis=0))
        global_max = np.maximum(global_max, verts.max(axis=0))

        name = html.escape(str(part.get("name") or f"AMS {idx + 1}"), quote=True)
        rgb_hex, rgba_hex = _normalize_color_rgba_hex(str(part.get("color_hex") or "#E8C088FF"))
        extruder = int(part.get("extruder") or (idx + 1))
        prepared.append(
            {
                "name": name,
                "rgb_hex": html.escape(rgb_hex, quote=True),
                "rgba_hex": html.escape(rgba_hex, quote=True),
                "extruder": extruder,
                "verts": verts,
                "faces": faces,
                "obj_uuid": str(uuid.uuid4()),
                "comp_uuid": str(uuid.uuid4()),
                "part_uuid": str(uuid.uuid4()),
            }
        )

    # Shift assembly together so XY is centered at (0, 0) and bottom sits at Z = 0.0
    xy_center = (global_min[:2] + global_max[:2]) / 2.0
    shift = np.array([-xy_center[0], -xy_center[1], -global_min[2]], dtype=np.float64)

    safe_asm = html.escape(assembly_name or "Studio3DAssembly", quote=True)
    safe_desc = html.escape(description or "Multi-color Bambu Studio AMS 3D model", quote=True)
    cx, cy = float(center_on_plate_mm[0]), float(center_on_plate_mm[1])
    asm_id = len(prepared) + 1
    today_iso = time.strftime("%Y-%m-%d")

    # 1. Build 3D/Objects/object_1.model containing each color mesh & basematerials
    obj_buf = io.StringIO()
    obj_buf.write('<?xml version="1.0" encoding="UTF-8"?>\n')
    obj_buf.write(
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
        'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" '
        'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" '
        'requiredextensions="p">\n'
    )
    obj_buf.write('  <metadata name="BambuStudio:3mfVersion">1</metadata>\n')
    obj_buf.write("  <resources>\n")
    obj_buf.write('    <basematerials id="999">\n')
    for p in prepared:
        obj_buf.write(f'      <base name="{p["name"]}" displaycolor="{p["rgba_hex"]}" />\n')
    obj_buf.write("    </basematerials>\n")

    for idx, p in enumerate(prepared):
        obj_id = idx + 1
        verts = p["verts"] + shift
        faces = p["faces"]
        obj_buf.write(
            f'    <object id="{obj_id}" p:UUID="{p["obj_uuid"]}" '
            f'name="{p["name"]}" type="model" pid="999" pindex="{idx}">\n'
        )
        obj_buf.write("      <mesh>\n")
        obj_buf.write("        <vertices>\n")
        obj_buf.write(
            "\n".join(
                f'          <vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}" />'
                for x, y, z in verts
            )
        )
        obj_buf.write("\n        </vertices>\n")
        obj_buf.write("        <triangles>\n")
        obj_buf.write(
            "\n".join(
                f'          <triangle v1="{v1}" v2="{v2}" v3="{v3}" />'
                for v1, v2, v3 in faces
            )
        )
        obj_buf.write("\n        </triangles>\n")
        obj_buf.write("      </mesh>\n")
        obj_buf.write("    </object>\n")

    obj_buf.write("  </resources>\n")
    obj_buf.write("</model>\n")
    object_model_xml = obj_buf.getvalue().encode("utf-8")

    # 2. Build 3D/3dmodel.model assembly referencing /3D/Objects/object_1.model
    asm_uuid = str(uuid.uuid4())
    build_uuid = str(uuid.uuid4())
    item_uuid = str(uuid.uuid4())

    main_buf = io.StringIO()
    main_buf.write('<?xml version="1.0" encoding="UTF-8"?>\n')
    main_buf.write(
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
        'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" '
        'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" '
        'requiredextensions="p">\n'
    )
    main_buf.write('  <metadata name="Application">BambuStudio-02.09.02.62</metadata>\n')
    main_buf.write('  <metadata name="BambuStudio:3mfVersion">1</metadata>\n')
    main_buf.write(f'  <metadata name="CreationDate">{today_iso}</metadata>\n')
    main_buf.write(f'  <metadata name="Description">{safe_desc}</metadata>\n')
    main_buf.write(f'  <metadata name="ModificationDate">{today_iso}</metadata>\n')
    main_buf.write(f'  <metadata name="Title">{safe_asm}</metadata>\n')
    main_buf.write("  <resources>\n")
    main_buf.write(f'    <object id="{asm_id}" p:UUID="{asm_uuid}" type="model">\n')
    main_buf.write("      <components>\n")
    for idx, p in enumerate(prepared):
        obj_id = idx + 1
        main_buf.write(
            f'        <component p:path="/3D/Objects/object_1.model" objectid="{obj_id}" '
            f'p:UUID="{p["comp_uuid"]}" transform="1 0 0 0 1 0 0 0 1 0 0 0" />\n'
        )
    main_buf.write("      </components>\n")
    main_buf.write("    </object>\n")
    main_buf.write("  </resources>\n")
    main_buf.write(f'  <build p:UUID="{build_uuid}">\n')
    main_buf.write(
        f'    <item objectid="{asm_id}" p:UUID="{item_uuid}" '
        f'transform="1 0 0 0 1 0 0 0 1 {cx:.2f} {cy:.2f} 0" printable="1" />\n'
    )
    main_buf.write("  </build>\n")
    main_buf.write("</model>\n")
    main_model_xml = main_buf.getvalue().encode("utf-8")

    # 3. Build Metadata/model_settings.config for Bambu Studio / OrcaSlicer AMS extruder binding
    total_faces = sum(len(p["faces"]) for p in prepared)
    source_file = html.escape(out.name, quote=True)
    ms_buf = io.StringIO()
    ms_buf.write("<?xml version='1.0' encoding='utf-8'?>\n")
    ms_buf.write("<config>\n")
    ms_buf.write(f'  <object id="{asm_id}">\n')
    ms_buf.write(f'    <metadata key="name" value="{safe_asm}" />\n')
    ms_buf.write('    <metadata key="extruder" value="1" />\n')
    ms_buf.write(f'    <metadata face_count="{total_faces}" />\n')
    for idx, p in enumerate(prepared):
        part_id = idx + 1
        f_cnt = len(p["faces"])
        ms_buf.write(f'    <part id="{part_id}" subtype="normal_part" uuid="{p["part_uuid"]}">\n')
        ms_buf.write(f'      <metadata key="name" value="{p["name"]}" />\n')
        ms_buf.write('      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1" />\n')
        ms_buf.write(f'      <metadata key="source_file" value="{source_file}" />\n')
        ms_buf.write('      <metadata key="source_object_id" value="0" />\n')
        ms_buf.write(f'      <metadata key="source_volume_id" value="{idx}" />\n')
        ms_buf.write('      <metadata key="source_offset_x" value="0" />\n')
        ms_buf.write('      <metadata key="source_offset_y" value="0" />\n')
        ms_buf.write('      <metadata key="source_offset_z" value="0" />\n')
        ms_buf.write(f'      <metadata key="extruder" value="{p["extruder"]}" />\n')
        ms_buf.write(
            f'      <mesh_stat face_count="{f_cnt}" edges_fixed="0" degenerate_facets="0" '
            'facets_removed="0" facets_reversed="0" backwards_edges="0" />\n'
        )
        ms_buf.write("    </part>\n")
    ms_buf.write("  </object>\n")
    ms_buf.write("  <plate>\n")
    ms_buf.write('    <metadata key="plater_id" value="1" />\n')
    ms_buf.write(f'    <metadata key="plater_name" value="{safe_asm}" />\n')
    ms_buf.write('    <metadata key="locked" value="false" />\n')
    ms_buf.write('    <metadata key="filament_map_mode" value="Auto For Flush" />\n')
    ms_buf.write('    <metadata key="gcode_file" value="" />\n')
    ms_buf.write("    <model_instance>\n")
    ms_buf.write(f'      <metadata key="object_id" value="{asm_id}" />\n')
    ms_buf.write('      <metadata key="instance_id" value="0" />\n')
    ms_buf.write('      <metadata key="identify_id" value="1" />\n')
    ms_buf.write("    </model_instance>\n")
    ms_buf.write("  </plate>\n")
    ms_buf.write("  <assemble>\n")
    ms_buf.write(
        f'    <assemble_item object_id="{asm_id}" instance_id="0" '
        f'transform="1 0 0 0 1 0 0 0 1 {cx:.2f} {cy:.2f} 0" offset="0 0 0" />\n'
    )
    ms_buf.write("  </assemble>\n")
    ms_buf.write("</config>\n")
    model_settings_xml = ms_buf.getvalue().encode("utf-8")

    # 4. Build Metadata/project_settings.config with AMS filament colours
    max_ext = max(p["extruder"] for p in prepared)
    colours = ["#E8C088"] * max_ext
    for p in prepared:
        colours[p["extruder"] - 1] = p["rgb_hex"]

    project_settings = {
        "filament_colour": colours,
        "filament_type": ["PLA"] * max_ext,
        "filament_settings_id": ["Generic PLA @BBL A1"] * max_ext,
        "layer_height": f"{float(layer_height):.2f}",
        "enable_prime_tower": "1",
    }
    project_settings_json = json.dumps(project_settings, ensure_ascii=False, indent=4).encode("utf-8")

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("[Content_Types].xml", BAMBU_CONTENT_TYPES_XML.encode("utf-8"))
        zf.writestr("_rels/.rels", RELS_XML.encode("utf-8"))
        zf.writestr("3D/_rels/3dmodel.model.rels", MODEL_RELS_XML.encode("utf-8"))
        zf.writestr("3D/Objects/object_1.model", object_model_xml)
        zf.writestr("3D/3dmodel.model", main_model_xml)
        zf.writestr("Metadata/model_settings.config", model_settings_xml)
        zf.writestr("Metadata/project_settings.config", project_settings_json)

    reloaded = trimesh.load(out)
    if isinstance(reloaded, trimesh.Scene):
        geoms = [
            g
            for g in reloaded.geometry.values()
            if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0
        ]
        if not geoms:
            raise RuntimeError("Üretilen çok parçalı .3mf dosyası doğrulanamadı.")
    elif not isinstance(reloaded, trimesh.Trimesh) or len(reloaded.faces) == 0:
        raise RuntimeError("Üretilen çok parçalı .3mf dosyası geçerli mesh içermiyor.")

    return str(out)


def export_multipart_to_3mf(
    parts: list[dict[str, Any]],
    out_path: Path | str,
    assembly_name: str = "Studio3DAssembly",
    center_on_plate_mm: tuple[float, float] = (128.0, 128.0),
) -> str:
    """Export multiple named Trimesh parts as a multi-color Bambu Studio / OrcaSlicer .3mf assembly."""
    return export_bambu_multicolor_3mf(
        parts=parts,
        out_path=out_path,
        assembly_name=assembly_name,
        center_on_plate_mm=center_on_plate_mm,
    )
