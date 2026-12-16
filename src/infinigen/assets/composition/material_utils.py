# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: Stamatis Alexandropoulos


import bpy


def _iter_principled_bsdfs(mat):
    if not getattr(mat, "use_nodes", False) or not mat.node_tree:
        return
    for node in mat.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            yield node


def disable_mirror_specular():
    for mat in bpy.data.materials:
        if "mirror" not in mat.name.lower():
            continue
        for node in _iter_principled_bsdfs(mat):
            if "Specular" in node.inputs:
                node.inputs["Specular"].default_value = 0.0
            if "Metallic" in node.inputs:
                node.inputs["Metallic"].default_value = 0.0
            if "Roughness" in node.inputs:
                node.inputs["Roughness"].default_value = 1.0


def disable_glass_transmission():
    for mat in bpy.data.materials:
        for node in _iter_principled_bsdfs(mat):
            if "Transmission" in node.inputs:
                node.inputs["Transmission"].default_value = 0.0
            if "IOR" in node.inputs:
                node.inputs["IOR"].default_value = 1.0
            if "Roughness" in node.inputs:
                node.inputs["Roughness"].default_value = 1.0


def disable_glass_bsdf():
    for mat in bpy.data.materials:
        if not getattr(mat, "use_nodes", False) or not mat.node_tree:
            continue
        for node in mat.node_tree.nodes:
            if node.type != "MIX_SHADER":
                continue
            for slot_idx in (1, 2):
                if slot_idx >= len(node.inputs):
                    continue
                inp = node.inputs[slot_idx]
                if not inp.is_linked:
                    continue
                from_node = inp.links[0].from_node
                if from_node.type != "BSDF_GLASS":
                    continue
                fac = node.inputs.get("Fac")
                if fac is not None and not fac.is_linked:
                    fac.default_value = 0.0 if slot_idx == 2 else 1.0
