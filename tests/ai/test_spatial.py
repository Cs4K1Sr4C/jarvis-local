"""Spatial intelligence: mesh measurement, Three.js scene analysis, parametric configuration rules."""

import asyncio
import base64
import json
import struct

import numpy as np
import pytest

from jarvis_ai.spatial import analyse_scene, check_configuration, evaluate, measure_mesh, parse_mesh
from jarvis_core.errors import SchemaValidationError
from tests.ai.helpers import make_ai
from tests.support import RoutedLLM

CUBE = [(0, 0, 0), (2, 0, 0), (2, 3, 0), (0, 3, 0), (0, 0, 4), (2, 0, 4), (2, 3, 4), (0, 3, 4)]
QUADS = [(1, 4, 3, 2), (5, 6, 7, 8), (1, 2, 6, 5), (2, 3, 7, 6), (3, 4, 8, 7), (4, 1, 5, 8)]  # outward-facing, 1-based


def obj(vertices=CUBE, faces=QUADS) -> bytes:
    return ("\n".join(f"v {x} {y} {z}" for x, y, z in vertices) + "\n" + "\n".join("f " + " ".join(f"{i}/1/1" for i in f) for f in faces)).encode()


def triangles():
    vertices, faces = parse_mesh(obj(), "obj")
    return vertices[faces]


def test_a_closed_mesh_is_measured_and_an_open_one_is_not_given_a_volume():
    vertices, faces = parse_mesh(obj(), ".OBJ")
    box = measure_mesh(vertices, faces)
    assert (box["vertices"], box["triangles"], box["watertight"]) == (8, 12, True)
    assert box["bounds"]["size"] == [2.0, 3.0, 4.0] and box["surface_area"] == 52.0 and box["volume"] == 24.0
    assert box["centre_of_mass"] == [1.0, 1.5, 2.0] and box["inward_facing"] is False
    inside_out = measure_mesh(*parse_mesh(obj(faces=[f[::-1] for f in QUADS]), "obj"))
    assert inside_out["volume"] == 24.0 and inside_out["inward_facing"] is True
    lidless = measure_mesh(*parse_mesh(obj(faces=QUADS[1:]), "obj"))
    assert lidless["watertight"] is False and lidless["open_edges"] == 4 and lidless["volume"] is None  # a volume would be a guess
    for bad in (b"v 0 0 zero\nf 1 2 3", b"v 0 0 0\nf 1 2 9"):
        with pytest.raises(SchemaValidationError):
            parse_mesh(bad, "obj")
    with pytest.raises(SchemaValidationError):
        parse_mesh(b"", "fbx")
    with pytest.raises(SchemaValidationError):
        measure_mesh(*parse_mesh(b"v 0 0 0\n", "obj"))


def test_stl_and_gltf_files_give_the_same_measurements():
    tris = triangles().astype("<f4")
    binary = b"\0" * 80 + struct.pack("<I", len(tris)) + b"".join(struct.pack("<3f", 0, 0, 0) + t.tobytes() + b"\0\0" for t in tris)
    ascii_stl = ("solid cube\n" + "".join("facet normal 0 0 0\nouter loop\n" + "".join(f"vertex {v[0]} {v[1]} {v[2]}\n" for v in t) + "endloop\nendfacet\n"
                                          for t in tris) + "endsolid cube\n").encode()
    for data in (binary, ascii_stl):
        measured = measure_mesh(*parse_mesh(data, "stl"))
        assert measured["vertices"] == 8 and measured["watertight"] and measured["volume"] == 24.0  # repeated corners are welded

    vertices, faces = parse_mesh(obj(), "obj")
    positions, indices = vertices.astype("<f4").tobytes(), faces.astype("<u2").tobytes()
    document = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0, "translation": [10, 0, 0], "scale": [2, 1, 1]}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
                "accessors": [{"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3"},
                              {"bufferView": 1, "componentType": 5123, "count": 36, "type": "SCALAR"}],
                "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(positions)},
                                {"buffer": 0, "byteOffset": len(positions), "byteLength": len(indices)}],
                "buffers": [{"byteLength": len(positions) + len(indices)}]}
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    payload = positions + indices
    glb = (b"glTF" + struct.pack("<II", 2, 12 + 8 + len(text) + 8 + len(payload)) + struct.pack("<II", len(text), 0x4E4F534A) + text
           + struct.pack("<II", len(payload), 0x004E4942) + payload)
    moved = measure_mesh(*parse_mesh(glb, "glb"))
    assert moved["bounds"]["min"] == [10.0, 0.0, 0.0] and moved["bounds"]["size"] == [4.0, 3.0, 4.0] and moved["volume"] == 48.0  # node transform applied
    document["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64.b64encode(payload).decode()
    assert measure_mesh(*parse_mesh(json.dumps(document).encode(), "gltf"))["volume"] == 48.0
    document["buffers"][0]["uri"] = "cube.bin"
    with pytest.raises(SchemaValidationError, match="external buffer"):
        parse_mesh(json.dumps(document).encode(), "gltf")


def at(x, y, z, sx=1.0, sy=1.0, sz=1.0):
    return [sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, sz, 0, x, y, z, 1]  # column-major, as Three.js stores it


SCENE = {"metadata": {"type": "Object", "version": 4.6},
         "geometries": [{"uuid": "g-top", "type": "BoxGeometry", "width": 2, "height": 0.1, "depth": 1},
                        {"uuid": "g-leg", "type": "CylinderGeometry", "radiusTop": 0.05, "radiusBottom": 0.05, "height": 0.7},
                        {"uuid": "g-ball", "type": "SphereGeometry", "radius": 0.1},
                        {"uuid": "g-room", "type": "BoxGeometry", "width": 6, "height": 3, "depth": 6},
                        {"uuid": "g-raw", "type": "BufferGeometry", "data": {"attributes": {"position": {"itemSize": 3, "array": [0, 0, 0, 1, 0, 0, 0, 1, 0]}}}}],
         "materials": [{"uuid": "m-oak", "type": "MeshStandardMaterial", "color": 9127187}],
         "object": {"type": "Scene", "name": "Showroom", "children": [
             {"type": "Mesh", "name": "Room", "geometry": "g-room", "matrix": at(0, 1.5, 0)},
             {"type": "Group", "name": "Table", "matrix": at(1, 0, 0), "children": [
                 {"type": "Mesh", "name": "Top", "geometry": "g-top", "material": "m-oak", "matrix": at(0, 0.75, 0)},
                 {"type": "Mesh", "name": "Leg", "geometry": "g-leg", "matrix": at(-0.9, 0.35, 0.4)}]},
             {"type": "Mesh", "name": "Ball", "geometry": "g-ball", "matrix": at(1, 0.9, 0)},
             {"type": "Mesh", "name": "Lamp", "geometry": "g-ball", "matrix": at(1, 2.0, 0)},
             {"type": "Mesh", "name": "Crate", "geometry": "g-top", "matrix": at(1.5, 0.78, 0)},
             {"type": "Mesh", "name": "Ghost", "geometry": "g-raw", "visible": False},
             {"type": "PointLight", "name": "Sun"}]}}


def test_scene_analysis_places_objects_in_world_space_and_relates_them():
    found = analyse_scene(SCENE)
    by_name = {o["name"]: o for o in found["objects"]}
    assert set(by_name) == {"Room", "Top", "Leg", "Ball", "Lamp", "Crate"}  # lights and hidden objects have no extent
    assert by_name["Top"]["centre"] == [1.0, 0.75, 0.0] and by_name["Top"]["size"] == [2.0, 0.1, 1.0]  # the group's offset is applied
    assert by_name["Top"]["colour"] == "#8b4513" and by_name["Top"]["path"] == "Showroom/Table/Top"
    assert by_name["Leg"]["on_floor"] and not by_name["Top"]["on_floor"]
    facts = {(r["subject"], r["relation"], r["object"]) for r in found["relations"]}
    assert {("Top", "inside", "Room"), ("Top", "rests on", "Leg"), ("Ball", "rests on", "Top"), ("Lamp", "above", "Top")} <= facts
    clash = next(r for r in found["relations"] if r["relation"] == "intersects")
    assert (clash["subject"], clash["object"]) == ("Top", "Crate") and clash["depth"] == pytest.approx(0.07)
    assert next(r for r in found["relations"] if r["subject"] == "Lamp" and r["object"] == "Ball")["gap"] == pytest.approx(0.9)
    assert found["bounds"]["size"] == [6.0, 3.0, 6.0] and found["counts"]["Mesh"] == 7 and found["counts"]["PointLight"] == 1
    assert analyse_scene({"object": {"type": "Scene"}})["objects"] == []
    for bad in ({}, {"object": []}):
        with pytest.raises(SchemaValidationError):
            analyse_scene(bad)
    with pytest.raises(SchemaValidationError):
        analyse_scene(SCENE, up="w")


WARDROBE = {"parameters": {"width": {"type": "number", "min": 400, "max": 3000, "step": 50, "unit": "mm"},
                           "height": {"type": "integer", "min": 1800, "max": 2600, "default": 2200},
                           "doors": {"type": "integer", "min": 1, "max": 6},
                           "finish": {"type": "enum", "options": ["oak", "white", "glass"]},
                           "soft_close": {"type": "boolean", "default": False},
                           "plinth": {"type": "number", "min": 0, "max": 150, "locked": True, "default": 100}},
            "constraints": [{"expr": "width / doors <= 600", "message": "a door may be at most 600 mm wide"},
                            {"expr": "width / doors >= 300", "message": "a door must be at least 300 mm wide"},
                            {"expr": "finish != 'glass' or soft_close", "message": "glass doors need soft-close hinges"}]}


def test_configuration_rules_are_checked_and_the_nearest_fix_is_suggested():
    good = check_configuration(WARDROBE, {"width": 1800, "doors": 3, "finish": "oak"})
    assert good["valid"] and good["values"]["height"] == 2200 and good["suggestions"] == []
    wide = check_configuration(WARDROBE, {"width": 2000, "doors": 3, "finish": "oak"})
    assert not wide["valid"] and [p["message"] for p in wide["problems"]] == ["a door may be at most 600 mm wide"]
    fixes = {s["parameter"]: s["to"] for s in wide["suggestions"]}
    assert fixes == {"width": 1800, "doors": 4} and wide["suggestions"][0]["parameter"] == "width"  # the smaller relative change comes first
    glass = check_configuration(WARDROBE, {"width": 1200, "doors": 2, "finish": "glass"})
    assert {s["parameter"]: s["to"] for s in glass["suggestions"]} == {"finish": "oak", "soft_close": True}
    off = check_configuration(WARDROBE, {"width": 1234, "doors": 9, "finish": "pine", "soft_close": "yes", "colour": "red"})
    assert len([p for p in off["problems"] if p["kind"] == "parameter"]) == 4 and off["unknown"] == ["colour"]
    assert check_configuration(WARDROBE, {"width": 1200})["missing"] == ["doors", "finish"]
    assert evaluate("min(a, b) * 2 == 4 and c in ['x', 'y'] and not d and 1 < a <= 2", {"a": 2, "b": 5, "c": "y", "d": False}) is True
    for attack in ("__import__('os').system('id')", "a.__class__", "9 ** 9 ** 9", "(lambda: 1)()", "[x for x in a]", "ghost > 1", "a / 0 > 1"):
        with pytest.raises(SchemaValidationError):
            evaluate(attack, {"a": 2})


def test_a_model_may_propose_changes_but_only_valid_ones_are_accepted(tmp_path):
    replies = ['{"changes": {"width": 2400, "doors": 4, "plinth": 0}, "reason": "wider, with one more door"}',
               '{"changes": {"width": 2400}, "reason": "wider"}', "Sure! I made it wider.", "The lamp hangs 0.9 above the ball."]
    seen = []

    async def go():
        rt, ai, _ = make_ai(tmp_path, llm=RoutedLLM(lambda messages, tools: seen.append(messages) or replies.pop(0)))
        await rt.start()
        start = {"width": 1800, "doors": 3, "finish": "oak"}
        done = await ai.spatial.configure(WARDROBE, start, request="make it as wide as four doors allow")
        proposal = done["proposal"]
        assert proposal["accepted"] and proposal["changes"] == {"width": 2400, "doors": 4} and proposal["ignored"] == ["plinth"]  # locked
        assert proposal["check"]["valid"] and done["values"]["width"] == 1800  # the caller applies it; nothing was changed here
        broken = (await ai.spatial.configure(WARDROBE, start, request="wider"))["proposal"]
        assert not broken["accepted"] and broken["rejected"] == "a door may be at most 600 mm wide"
        prose = (await ai.spatial.configure(WARDROBE, start, request="wider"))["proposal"]
        assert not prose["accepted"] and "not a usable proposal" in prose["rejected"]
        answered = await ai.spatial.scene(SCENE, question="How far is the lamp above the ball?")
        assert answered["answer"].startswith("The lamp hangs") and '"relation": "above"' in seen[-1][-1]["content"]
        assert "matrix" not in seen[-1][-1]["content"]  # the model reads computed facts, not the raw file
        assert ai.spatial.mesh(obj(), "obj")["volume"] == 24.0
        await rt.close()

    asyncio.run(go())
