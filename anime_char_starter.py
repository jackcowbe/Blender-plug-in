bl_info = {
    "name": "Anime Character Starter (二游建模助手)",
    "author": "Custom Tool",
    "version": (1, 0, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar (N) > 二游建模",
    "description": "專為二次元角色建模設計的起手工具：對稱頭部起手球、曲線髮片、三渲二預覽材質、反轉黑邊與骨架快速切換",
    "category": "Mesh",
}

import math
import random
import numpy as np
import bpy
import bmesh
import gpu
from gpu_extras.batch import batch_for_shader
from bpy_extras import view3d_utils
from mathutils import Vector, Euler
from mathutils.bvhtree import BVHTree


def _ensure_collection(name):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col


def _get_or_create_hair_profile():
    """建立二游髮片用的月牙弧形斷面曲線（兩側微內彎，貼合頭型不穿模）。"""
    prof_name = "Anime_Hair_Profile"
    curve_data = bpy.data.curves.get(prof_name)
    if curve_data is None:
        curve_data = bpy.data.curves.new(prof_name, type="CURVE")
        curve_data.dimensions = "2D"
    else:
        curve_data.splines.clear()

    spline = curve_data.splines.new("POLY")
    # 月牙微弧斷面：寬度適中 (±0.085)，背脊隆起、兩側微收，避免邊緣插進頭皮
    pts = [
        (-0.085, -0.008, 0.0, 1.0),
        (-0.042, 0.016, 0.0, 1.0),
        (0.0, 0.024, 0.0, 1.0),
        (0.042, 0.016, 0.0, 1.0),
        (0.085, -0.008, 0.0, 1.0),
        (0.0, -0.014, 0.0, 1.0),
    ]
    spline.points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        spline.points[i].co = p
    spline.use_cyclic_u = True

    obj = bpy.data.objects.get(prof_name)
    if obj is None:
        obj = bpy.data.objects.new(prof_name, curve_data)
        col = _ensure_collection("Anime_Helper_Assets")
        col.objects.link(obj)
        obj.hide_viewport = True
        obj.hide_render = True
    return obj


def _get_or_create_toon_material():
    """建立基礎三渲二預覽材質（Diffuse -> ShaderToRGB -> ColorRamp）。"""
    mat_name = "Anime_Toon_Preview"
    mat = bpy.data.materials.get(mat_name)
    if mat is not None:
        return mat

    mat = bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (450, 0)

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (180, 0)
    ramp.color_ramp.interpolation = "CONSTANT"
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.72, 0.72, 0.78, 1.0)
    ramp.color_ramp.elements[1].position = 0.42
    ramp.color_ramp.elements[1].color = (0.98, 0.96, 0.95, 1.0)

    s2rgb = nt.nodes.new("ShaderNodeShaderToRGB")
    s2rgb.location = (-20, 0)

    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diff.location = (-220, 0)
    diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

    nt.links.new(diff.outputs["BSDF"], s2rgb.inputs["Shader"])
    nt.links.new(s2rgb.outputs["Color"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], out.inputs["Surface"])
    return mat


def _get_or_create_outline_material():
    """建立反轉法線描邊用的純黑材質（開啟背面剔除）。"""
    mat_name = "Anime_Outline_Black"
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(mat_name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()

        out = nt.nodes.new("ShaderNodeOutputMaterial")
        out.location = (220, 0)

        emis = nt.nodes.new("ShaderNodeEmission")
        emis.location = (0, 0)
        emis.inputs["Color"].default_value = (0.04, 0.03, 0.05, 1.0)
        emis.inputs["Strength"].default_value = 1.0

        nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])

    mat.use_backface_culling = True
    return mat


class ANIME_OT_create_head_blockout(bpy.types.Operator):
    """生成全四邊形、已砍半且開啟鏡像 Clipping 的二游頭部起手球"""
    bl_idname = "anime.create_head_blockout"
    bl_label = "生成頭部起手球"
    bl_options = {"REGISTER", "UNDO"}

    radius: bpy.props.FloatProperty(
        name="半徑",
        default=0.12,
        min=0.02,
        max=2.0,
    )

    def execute(self, context):
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        # cuts=3 會產生偶數格 (4x4)，確保正中間 X=0 有一條完整對稱線
        bmesh.ops.subdivide_edges(
            bm,
            edges=bm.edges[:],
            cuts=3,
            use_grid_fill=True,
        )
        for v in bm.verts:
            if v.co.length > 0:
                v.co = v.co.normalized() * self.radius

        # 精準沿 X=0 剖半，刪除 X < 0 的左半邊，確保無縫貼合 Mirror
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            plane_co=(0.0, 0.0, 0.0),
            plane_no=(1.0, 0.0, 0.0),
            clear_inner=True,
        )
        for v in bm.verts:
            if abs(v.co.x) <= 1e-4:
                v.co.x = 0.0

        mesh = bpy.data.meshes.new("Anime_Head_Blockout")
        bm.to_mesh(mesh)
        bm.free()

        obj = bpy.data.objects.new("Anime_Head_Blockout", mesh)
        context.collection.objects.link(obj)
        obj.location = Vector((0.0, 0.0, 1.5))

        # 套用平滑著色與 Mirror 修改器
        for poly in mesh.polygons:
            poly.use_smooth = True

        mirror = obj.modifiers.new(name="Mirror", type="MIRROR")
        mirror.use_axis = (True, False, False)
        mirror.use_clip = True
        mirror.merge_threshold = 0.001

        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        context.view_layer.objects.active = obj

        # 開啟衰減編輯並自動配好適合下巴/臉頰微調的圓圈大小
        context.scene.tool_settings.use_proportional_edit = True
        context.scene.tool_settings.proportional_edit_falloff = "SMOOTH"
        context.scene.tool_settings.proportional_size = self.radius * 0.6

        self.report({"INFO"}, "已建立對稱頭部起手球！按 Tab 進編輯模式用 G 即可拉臉型")
        return {"FINISHED"}


class ANIME_OT_create_hair_strand(bpy.types.Operator):
    """生成一條兩端漸細的二游曲線髮片（Edit Mode 下用 G 移動、Alt+S 調粗細）"""
    bl_idname = "anime.create_hair_strand"
    bl_label = "生成二游髮片曲線"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        profile_obj = _get_or_create_hair_profile()

        curve_data = bpy.data.curves.new("Anime_Hair_Strand", type="CURVE")
        curve_data.dimensions = "3D"
        curve_data.resolution_u = 12
        curve_data.bevel_mode = "OBJECT"
        curve_data.bevel_object = profile_obj
        curve_data.use_fill_caps = True

        spline = curve_data.splines.new("NURBS")
        # 4 個控制點：髮根略細 -> 中段飽滿 -> 髮尾尖細
        points = [
            (0.0, 0.0, 0.25, 1.0, 0.45),
            (0.0, -0.06, 0.14, 1.0, 1.0),
            (0.0, -0.09, -0.02, 1.0, 0.85),
            (0.0, -0.05, -0.18, 1.0, 0.05),
        ]
        spline.points.add(len(points) - 1)
        for i, (x, y, z, w, rad) in enumerate(points):
            spline.points[i].co = (x, y, z, w)
            spline.points[i].radius = rad
        spline.use_endpoint_u = True

        obj = bpy.data.objects.new("Anime_Hair_Strand", curve_data)
        context.collection.objects.link(obj)
        obj.location = context.scene.cursor.location.copy()
        if obj.location.length < 1e-4:
            obj.location = Vector((0.0, -0.12, 1.5))

        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        context.view_layer.objects.active = obj

        self.report({"INFO"}, "已生成髮片曲線！按 Tab 進編輯模式：G 移動、Alt+S 調粗細、E 延伸")
        return {"FINISHED"}


class ANIME_OT_apply_toon_shader(bpy.types.Operator):
    """為選中物件套用三渲二預覽材質並切換到材質預覽模式"""
    bl_idname = "anime.apply_toon_shader"
    bl_label = "套用三渲二預覽材質"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        meshes = [o for o in context.selected_objects if o.type == "MESH"]
        if not meshes:
            self.report({"WARNING"}, "請先選取至少一個 Mesh 物件")
            return {"CANCELLED"}

        toon_mat = _get_or_create_toon_material()
        for obj in meshes:
            if len(obj.data.materials) == 0:
                obj.data.materials.append(toon_mat)
            else:
                obj.data.materials[0] = toon_mat

        # 切換當前 3D 視窗到 Material Preview，直接看到卡通效果
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.shading.type = "MATERIAL"

        self.report({"INFO"}, f"已為 {len(meshes)} 個物件套用三渲二預覽材質")
        return {"FINISHED"}


class ANIME_OT_toggle_outline(bpy.types.Operator):
    """為選中物件一鍵開啟／關閉動漫黑線描邊（反轉法線 Solidify）"""
    bl_idname = "anime.toggle_outline"
    bl_label = "開關黑線描邊"
    bl_options = {"REGISTER", "UNDO"}

    thickness: bpy.props.FloatProperty(
        name="描邊粗細",
        default=0.004,
        min=0.0005,
        max=0.05,
        precision=4,
    )

    def execute(self, context):
        meshes = [o for o in context.selected_objects if o.type == "MESH"]
        if not meshes:
            self.report({"WARNING"}, "請先選取至少一個 Mesh 物件")
            return {"CANCELLED"}

        outline_mat = _get_or_create_outline_material()
        mod_name = "Anime_Outline"
        toggled_on = 0
        toggled_off = 0

        for obj in meshes:
            existing = obj.modifiers.get(mod_name)
            if existing is not None:
                obj.modifiers.remove(existing)
                toggled_off += 1
            else:
                # 確保第 0 槽有基礎材質，第 1 槽放黑邊材質
                if len(obj.data.materials) == 0:
                    obj.data.materials.append(_get_or_create_toon_material())
                outline_idx = None
                for idx, m in enumerate(obj.data.materials):
                    if m == outline_mat:
                        outline_idx = idx
                        break
                if outline_idx is None:
                    obj.data.materials.append(outline_mat)
                    outline_idx = len(obj.data.materials) - 1

                mod = obj.modifiers.new(name=mod_name, type="SOLIDIFY")
                mod.thickness = self.thickness
                mod.offset = 1.0
                mod.use_flip_normals = True
                mod.use_rim = False
                mod.material_offset = outline_idx
                toggled_on += 1

        self.report({"INFO"}, f"描邊切換完成（開啟 {toggled_on} / 關閉 {toggled_off}）")
        return {"FINISHED"}


class ANIME_OT_toggle_armatures(bpy.types.Operator):
    """一鍵隱藏／顯示場景中所有骨架"""
    bl_idname = "anime.toggle_armatures"
    bl_label = "隱藏 / 顯示所有骨架"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
        if not armatures:
            self.report({"INFO"}, "場景中沒有骨架")
            return {"CANCELLED"}

        any_visible = any(not a.hide_viewport for a in armatures)
        new_hide = any_visible
        for a in armatures:
            a.hide_viewport = new_hide
            a.hide_set(new_hide)

        state_str = "隱藏" if new_hide else "顯示"
        self.report({"INFO"}, f"已{state_str} {len(armatures)} 個骨架")
        return {"FINISHED"}


class ANIME_OT_tris_to_quads(bpy.types.Operator):
    """一鍵將選中網格的三角面還原為四邊形（等同 Edit Mode Alt+J）"""
    bl_idname = "anime.tris_to_quads"
    bl_label = "三角轉四邊形 (Alt+J)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = context.active_object
        if obj is None or obj.type != "MESH":
            self.report({"WARNING"}, "請先選取一個 Mesh 物件")
            return {"CANCELLED"}

        prev_mode = context.mode
        if prev_mode != "EDIT_MESH":
            bpy.ops.object.mode_set(mode="EDIT")

        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.tris_convert_to_quads()

        if prev_mode == "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        self.report({"INFO"}, f"已將 {obj.name} 轉換為四邊形布線")
        return {"FINISHED"}


class ANIME_OT_toggle_wireframe(bpy.types.Operator):
    """一鍵開關 3D 視窗線框疊加顯示"""
    bl_idname = "anime.toggle_wireframe"
    bl_label = "開關線框顯示"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        space = context.space_data
        if space and space.type == "VIEW_3D":
            space.overlay.show_wireframes = not space.overlay.show_wireframes
            state = "開啟" if space.overlay.show_wireframes else "關閉"
            self.report({"INFO"}, f"已{state}線框顯示")
            return {"FINISHED"}
        return {"CANCELLED"}


def _mesh_poll(self, obj):
    return obj.type == "MESH"


class AnimeHairSettings(bpy.types.PropertyGroup):
    head_object: bpy.props.PointerProperty(
        name="目標頭部",
        description="指定要長出頭髮的頭部模型（未指定時預設使用目前選取物件）",
        type=bpy.types.Object,
        poll=_mesh_poll,
    )
    bangs_drop: bpy.props.FloatProperty(
        name="瀏海長度",
        default=0.42,
        min=0.0,
        max=0.9,
        description="前額瀏海往下覆蓋臉部的比例",
    )
    back_length: bpy.props.FloatProperty(
        name="後髮長度",
        default=0.16,
        min=0.0,
        max=0.8,
        subtype="DISTANCE",
    )
    scalp_offset: bpy.props.FloatProperty(
        name="貼合距離",
        default=0.012,
        min=0.002,
        max=0.05,
        precision=4,
    )
    hair_thickness: bpy.props.FloatProperty(
        name="髮殼厚度",
        default=0.004,
        min=0.001,
        max=0.03,
        precision=4,
    )
    slit_width: bpy.props.FloatProperty(
        name="瀏海分縫寬度",
        default=0.28,
        min=0.0,
        max=0.48,
        description="下半部垂直拉開三角形窄縫的比例（0=不開縫，0.3=千咲風窄縫）",
    )
    head_z_top: bpy.props.FloatProperty(
        name="頭頂高度 Z",
        default=1.59,
        min=0.0,
        max=5.0,
        precision=3,
    )
    head_z_chin: bpy.props.FloatProperty(
        name="下巴高度 Z",
        default=1.35,
        min=0.0,
        max=5.0,
        precision=3,
    )


def _project_world_point_to_head(bvh, mat_world, mat_inv, world_pt, offset):
    """將世界座標點吸附到評估後的頭部網格表面，並沿法線往外推 offset。"""
    local_pt = mat_inv @ world_pt
    loc, normal, _idx, _dist = bvh.find_nearest(local_pt)
    if loc is None:
        return world_pt
    world_loc = mat_world @ loc
    world_nrm = (mat_world.to_3x3() @ normal).normalized()
    return world_loc + world_nrm * offset


def _create_curve_strand(col, profile_obj, name, pts_with_rad):
    """建立一條使用 Z_UP 扭轉模式的 NURBS 髮片曲線，確保扁平面貼合頭型。"""
    curve_data = bpy.data.curves.new(name, type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = 12
    curve_data.twist_mode = "Z_UP"
    curve_data.bevel_mode = "OBJECT"
    curve_data.bevel_object = profile_obj
    curve_data.use_fill_caps = True

    spline = curve_data.splines.new("NURBS")
    spline.points.add(len(pts_with_rad) - 1)
    for i, (co, rad) in enumerate(pts_with_rad):
        spline.points[i].co = (co.x, co.y, co.z, 1.0)
        spline.points[i].radius = rad
    spline.use_endpoint_u = True

    obj = bpy.data.objects.new(name, curve_data)
    col.objects.link(obj)
    return obj


class ANIME_OT_clear_auto_hair(bpy.types.Operator):
    """清除所有自動生成的頭髮曲線"""
    bl_idname = "anime.clear_auto_hair"
    bl_label = "清除自動頭髮"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        col = bpy.data.collections.get("Anime_Auto_Hair")
        if col is None:
            self.report({"INFO"}, "目前沒有自動生成的頭髮")
            return {"CANCELLED"}

        removed = 0
        for obj in list(col.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
            removed += 1

        self.report({"INFO"}, f"已清除 {removed} 條自動髮片")
        return {"FINISHED"}


def _build_head_bvh_and_verts(head_obj, depsgraph):
    """安全取得頭部完整世界頂點與 BVH 樹（若 depsgraph 未評估則自動退回 from_mesh + X 鏡像）。"""
    tmp_bm = bmesh.new()
    try:
        depsgraph.update()
        tmp_bm.from_object(head_obj, depsgraph)
    except Exception:
        tmp_bm.clear()
        tmp_bm.from_mesh(head_obj.data)
        if any(m.type == "MIRROR" and m.use_axis[0] for m in head_obj.modifiers):
            geom = tmp_bm.verts[:] + tmp_bm.edges[:] + tmp_bm.faces[:]
            bmesh.ops.mirror(tmp_bm, geom=geom, axis="X", merge_dist=0.001)
            bmesh.ops.recalc_face_normals(tmp_bm, faces=tmp_bm.faces[:])
    mat_world = head_obj.matrix_world.copy()
    world_verts = [mat_world @ v.co for v in tmp_bm.verts]
    bvh = BVHTree.FromBMesh(tmp_bm)
    tmp_bm.free()
    return world_verts, bvh


class ANIME_OT_auto_generate_hair(bpy.types.Operator):
    """依目標頭部尺寸生成千咲流派「平滑頭蓋＋前後髮簾」基礎髮殼（可直接用 K 小刀剪出分岔）"""
    bl_idname = "anime.auto_generate_hair"
    bl_label = "一鍵生成基礎髮殼"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        settings = context.scene.anime_hair_settings
        head_obj = settings.head_object or context.active_object
        if head_obj is None or head_obj.type != "MESH":
            self.report({"WARNING"}, "請先指定或選取一個頭部 Mesh 物件")
            return {"CANCELLED"}

        if settings.head_object is None:
            settings.head_object = head_obj

        depsgraph = context.evaluated_depsgraph_get()
        mat_world = head_obj.matrix_world.copy()
        mat_inv = mat_world.inverted()
        world_verts, bvh = _build_head_bvh_and_verts(head_obj, depsgraph)
        if not world_verts:
            self.report({"WARNING"}, "目標頭部沒有頂點")
            return {"CANCELLED"}

        min_x = min(v.x for v in world_verts)
        max_x = max(v.x for v in world_verts)
        min_y = min(v.y for v in world_verts)
        max_y = max(v.y for v in world_verts)
        max_z = max(v.z for v in world_verts)
        center_y = (min_y + max_y) * 0.5
        ry = max((max_y - min_y) * 0.5, 0.02)
        # 若頭模包含脖子，改抓臉部前方 (y < center_y) 的最低點當下巴，避免被脖子拉低中心
        front_verts = [v for v in world_verts if v.y < center_y - ry * 0.1]
        min_z = min(v.z for v in front_verts) if front_verts else min(v.z for v in world_verts)

        center = Vector(((min_x + max_x) * 0.5, center_y, (min_z + max_z) * 0.5))
        rx = max((max_x - min_x) * 0.5, 0.02)
        rz = max((max_z - min_z) * 0.5, 0.02)

        # bvh 已於上方透過 tmp_bm 建立完成

        # 清理舊的自動頭髮
        hair_col = _ensure_collection("Anime_Auto_Hair")
        for old in list(hair_col.objects):
            bpy.data.objects.remove(old, do_unlink=True)

        offset = settings.scalp_offset
        crown_z = max_z + offset
        n_u = 48  # 繞頭一圈 48 格，細緻度對齊千咲單片瀏海寬度
        n_v = 8   # 從頭頂到髮尾 8 層

        bm = bmesh.new()

        skull_elevations = [0.94, 0.78, 0.56, 0.30]  # 前 4 層貼合頭骨

        # 先計算每個 (v_idx, u_idx) 的理論座標，方便之後在指定直欄做「拉鍊開縫」
        grid_pos = [[None] * n_u for _ in range(n_v)]
        for v_idx in range(n_v):
            for u_idx in range(n_u):
                theta = (u_idx / n_u) * math.tau
                dir_xy = Vector((math.sin(theta), -math.cos(theta), 0.0))
                front_w = max(0.0, math.cos(theta))
                abs_ang = abs(math.atan2(math.sin(theta), math.cos(theta)))

                if abs_ang < math.radians(46.0):
                    zone_t = 0.0
                elif abs_ang < math.radians(82.0):
                    s = (abs_ang - math.radians(46.0)) / math.radians(36.0)
                    zone_t = s * s * (3.0 - 2.0 * s)
                else:
                    zone_t = 1.0

                bangs_bottom_z = center.z + rz * (0.28 - settings.bangs_drop * 0.85)
                back_bottom_z = min_z - settings.back_length
                target_bottom_z = bangs_bottom_z * (1.0 - zone_t) + back_bottom_z * zone_t

                if v_idx < len(skull_elevations):
                    elev = skull_elevations[v_idx]
                    r_scale = math.sqrt(max(0.04, 1.0 - elev * elev))
                    raw_p = Vector((
                        center.x + dir_xy.x * rx * r_scale,
                        center.y + dir_xy.y * ry * r_scale,
                        center.z + rz * elev,
                    ))
                    if raw_p.z < target_bottom_z:
                        raw_p.z = target_bottom_z
                    extra = 0.004 * front_w if v_idx >= 2 else 0.0
                    pos = _project_world_point_to_head(bvh, mat_world, mat_inv, raw_p, offset + extra)
                else:
                    drop_t = (v_idx - len(skull_elevations) + 1) / (n_v - len(skull_elevations))
                    top_ref_z = center.z + rz * skull_elevations[-1]
                    cur_z = top_ref_z * (1.0 - drop_t) + target_bottom_z * drop_t
                    flare = 1.04 + 0.06 * drop_t
                    pos = Vector((
                        center.x + dir_xy.x * (rx * flare + offset),
                        center.y + dir_xy.y * (ry * flare + offset),
                        cur_z,
                    ))
                grid_pos[v_idx][u_idx] = pos

        # 只在前額瀏海區從下方拉開窄縫，後腦與後頸保持 100% 連續披風（對齊正式設計稿）
        slit_cols = set()
        for u_idx in range(n_u):
            theta = (u_idx / n_u) * math.tau
            abs_ang = abs(math.atan2(math.sin(theta), math.cos(theta)))
            if abs_ang < math.radians(46.0):
                if u_idx % 3 == 1:
                    slit_cols.add(u_idx)

        slit_start_v = 4  # 從第 4 層以下開始裂開，上半部 100% 合併一體
        slit_w = settings.slit_width

        # 為每個 Quad 欄位的左右邊建立頂點（若無開縫則共用頂點，若有開縫且 v >= slit_start_v 則拆成左/右兩點並微退）
        col_left_v = [[None] * n_u for _ in range(n_v)]
        col_right_v = [[None] * n_u for _ in range(n_v)]

        for v_idx in range(n_v):
            # 先建立預設共用環頂點
            shared_v = [bm.verts.new(grid_pos[v_idx][u_idx]) for u_idx in range(n_u)]
            for u_idx in range(n_u):
                col_left_v[v_idx][u_idx] = shared_v[u_idx]
                u_next = (u_idx + 1) % n_u
                col_right_v[v_idx][u_idx] = shared_v[u_next]

            # 在 v >= slit_start_v 且屬於開縫位置的邊，將相鄰兩欄拆開並各自退縮形成三角形窄縫
            if v_idx >= slit_start_v and slit_w > 1e-4:
                open_t = (v_idx - slit_start_v) / max(1, (n_v - 1 - slit_start_v))
                for u_idx in slit_cols:
                    # 裂口從 slit_start_v 的 0 寬度漸增到底部的 slit_w
                    if open_t <= 0.0:
                        continue
                    u_prev = (u_idx - 1) % n_u
                    u_next = (u_idx + 1) % n_u
                    p_cur = grid_pos[v_idx][u_idx]
                    p_prev = grid_pos[v_idx][u_prev]
                    p_next = grid_pos[v_idx][u_next]

                    # 左片右緣往 u_prev 方向縮；右片左緣往 u_next 方向縮
                    p_l = p_cur.lerp(p_prev, slit_w * open_t)
                    p_r = p_cur.lerp(p_next, slit_w * open_t)
                    col_right_v[v_idx][u_prev] = bm.verts.new(p_l)
                    col_left_v[v_idx][u_idx] = bm.verts.new(p_r)

                # 移除未使用的孤立共用點（開縫處被替換掉的點）
                for u_idx in slit_cols:
                    if open_t > 0.0 and not shared_v[u_idx].link_faces:
                        pass  # 稍後統一清理孤立點

        # 連接每一圈四邊形 (Quads)
        for v_idx in range(n_v - 1):
            for u_idx in range(n_u):
                v_tl = col_left_v[v_idx][u_idx]
                v_tr = col_right_v[v_idx][u_idx]
                v_br = col_right_v[v_idx + 1][u_idx]
                v_bl = col_left_v[v_idx + 1][u_idx]
                bm.faces.new((v_tl, v_tr, v_br, v_bl))

        # 清理沒有連到面的多餘頂點
        loose = [v for v in bm.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")

        # 頭頂環改用 Grid Fill 填入全四邊形蓋，並把內部點微微隆起到 crown_z
        top_edges = [e for e in bm.edges if e.is_boundary and all(v in col_left_v[0] for v in e.verts)]
        if len(top_edges) >= 4:
            res = bmesh.ops.grid_fill(bm, edges=top_edges)
            top_ring_set = set(col_left_v[0])
            for f in res.get("faces", []):
                for v in f.verts:
                    if v not in top_ring_set:
                        d_xy = ((v.co.x - center.x) ** 2 + (v.co.y - center.y) ** 2) ** 0.5
                        t_dome = max(0.0, 1.0 - d_xy / max(rx * 0.4, 1e-4))
                        v.co.z = v.co.z + (crown_z - v.co.z) * (0.65 * t_dome)

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])

        mesh = bpy.data.meshes.new("Anime_Hair_Shell")
        bm.to_mesh(mesh)
        bm.free()

        for poly in mesh.polygons:
            poly.use_smooth = True

        hair_obj = bpy.data.objects.new("Anime_Hair_Shell", mesh)
        hair_col.objects.link(hair_obj)

        # 掛上厚度 (Solidify) + 平滑細分 (Subsurf)，剪開後邊緣也會自動變圓潤有厚度
        sol = hair_obj.modifiers.new(name="Hair_Thickness", type="SOLIDIFY")
        sol.thickness = settings.hair_thickness
        sol.offset = 1.0

        sub = hair_obj.modifiers.new(name="Hair_Smooth", type="SUBSURF")
        sub.levels = 1
        sub.render_levels = 2

        bpy.ops.object.select_all(action="DESELECT")
        hair_obj.select_set(True)
        context.view_layer.objects.active = hair_obj

        self.report({"INFO"}, "已生成基礎髮殼！按 Tab 進編輯模式後按 K 即可像剪紙一樣剪出瀏海分岔")
        return {"FINISHED"}


class ANIME_OT_smooth_hair_crown(bpy.types.Operator):
    """獨立工具：對選中的髮片（曲線或網格）上方加密頂點，並依高度梯度平滑貼合頭骨法線（安全帽化）"""
    bl_idname = "anime.smooth_hair_crown"
    bl_label = "上方貼頭平滑 (安全帽化)"
    bl_options = {"REGISTER", "UNDO"}

    step_lr: bpy.props.FloatProperty(
        name="梯度更新幅度 (η)",
        default=0.85,
        min=0.1,
        max=1.0,
        description="控制上方髮片往頭骨法線貼合的更新步長",
    )
    smooth_iters: bpy.props.IntProperty(
        name="平滑迭代次數",
        default=2,
        min=0,
        max=6,
    )

    def _head_weight(self, world_pt, center, rx, ry, rz, max_z):
        """連續可微的高度權重 w(z) ∈ [0, 1]：頭頂=1，眉線以下平滑降為0（保護髮尾與臉部）。"""
        brow_z = center.z + rz * 0.18
        if world_pt.z <= brow_z:
            return 0.0
        t = min(1.0, max(0.0, (world_pt.z - brow_z) / max(max_z - brow_z, 1e-4)))
        # Smoothstep：兩端導數為 0，過渡自然不折斷
        w = t * t * (3.0 - 2.0 * t)
        # 若在正臉前方偏下，額外衰減避免吸進鼻樑或眼窩
        if world_pt.y < center.y - ry * 0.35 and world_pt.z < center.z + rz * 0.35:
            w *= 0.35
        return w

    def _process_curve(self, obj, bvh, head_mat, head_inv, center, rx, ry, rz, max_z, offset):
        obj_mat = obj.matrix_world.copy()
        obj_inv = obj_mat.inverted()

        for spline in obj.data.splines:
            if spline.type != "NURBS" or len(spline.points) < 2:
                continue

            # 若控制點太少，對每一段做中點插值加密（讓頭頂弧度更圓滑）
            if len(spline.points) < 8:
                old_pts = [(Vector(p.co[:3]), p.radius) for p in spline.points]
                new_pts = []
                for i in range(len(old_pts) - 1):
                    p_a, r_a = old_pts[i]
                    p_b, r_b = old_pts[i + 1]
                    new_pts.append((p_a, r_a))
                    new_pts.append(((p_a + p_b) * 0.5, (r_a + r_b) * 0.5))
                new_pts.append(old_pts[-1])

                spline.points.add(len(new_pts) - len(old_pts))
                for i, (co, rad) in enumerate(new_pts):
                    spline.points[i].co = (co.x, co.y, co.z, 1.0)
                    spline.points[i].radius = rad

            # 1) 依高度梯度權重 w(z) 往頭部法線方向更新位置
            n_pts = len(spline.points)
            world_pts = [obj_mat @ Vector(p.co[:3]) for p in spline.points]
            weights = [self._head_weight(wp, center, rx, ry, rz, max_z) for wp in world_pts]

            for i in range(n_pts):
                w = weights[i]
                if w <= 1e-4:
                    continue
                target_wp = _project_world_point_to_head(bvh, head_mat, head_inv, world_pts[i], offset)
                world_pts[i] = world_pts[i].lerp(target_wp, self.step_lr * w)

            # 2) 1D Laplacian 平滑（僅在 w > 0 的上方區域做，讓每根髮片順著頭蓋融合）
            for _ in range(self.smooth_iters):
                smoothed = list(world_pts)
                for i in range(1, n_pts - 1):
                    w = weights[i]
                    if w <= 1e-4:
                        continue
                    avg = (world_pts[i - 1] + world_pts[i + 1]) * 0.5
                    cand = world_pts[i].lerp(avg, 0.5 * w)
                    # 平滑後再貼回頭骨法線，維持安全帽厚度不塌陷
                    smoothed[i] = _project_world_point_to_head(bvh, head_mat, head_inv, cand, offset)
                world_pts = smoothed

            for i, wp in enumerate(world_pts):
                lp = obj_inv @ wp
                spline.points[i].co = (lp.x, lp.y, lp.z, 1.0)

    def _process_mesh(self, obj, bvh, head_mat, head_inv, center, rx, ry, rz, max_z, offset):
        obj_mat = obj.matrix_world.copy()
        obj_inv = obj_mat.inverted()
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()

        world_pts = [obj_mat @ v.co for v in bm.verts]
        weights = [self._head_weight(wp, center, rx, ry, rz, max_z) for wp in world_pts]

        for i, v in enumerate(bm.verts):
            w = weights[i]
            if w <= 1e-4:
                continue
            target_wp = _project_world_point_to_head(bvh, head_mat, head_inv, world_pts[i], offset)
            world_pts[i] = world_pts[i].lerp(target_wp, self.step_lr * w)

        for _ in range(self.smooth_iters):
            next_pts = list(world_pts)
            for i, v in enumerate(bm.verts):
                w = weights[i]
                if w <= 1e-4 or not v.link_edges:
                    continue
                avg = sum((world_pts[e.other_vert(v).index] for e in v.link_edges), Vector()) / len(v.link_edges)
                cand = world_pts[i].lerp(avg, 0.5 * w)
                next_pts[i] = _project_world_point_to_head(bvh, head_mat, head_inv, cand, offset)
            world_pts = next_pts

        for i, v in enumerate(bm.verts):
            v.co = obj_inv @ world_pts[i]

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()

    def execute(self, context):
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        settings = context.scene.anime_hair_settings
        head_obj = settings.head_object or bpy.data.objects.get("Anime_Head_Blockout")
        if head_obj is None or head_obj.type != "MESH":
            self.report({"WARNING"}, "請先在面板指定「目標頭部」物件")
            return {"CANCELLED"}

        targets = [o for o in context.selected_objects if o != head_obj and o.type in {"CURVE", "MESH"}]
        if not targets:
            self.report({"WARNING"}, "請先選取至少一個髮片（曲線或 Mesh）")
            return {"CANCELLED"}

        depsgraph = context.evaluated_depsgraph_get()
        head_mat = head_obj.matrix_world.copy()
        head_inv = head_mat.inverted()
        world_verts, bvh = _build_head_bvh_and_verts(head_obj, depsgraph)

        min_x = min(v.x for v in world_verts)
        max_x = max(v.x for v in world_verts)
        min_y = min(v.y for v in world_verts)
        max_y = max(v.y for v in world_verts)
        max_z = max(v.z for v in world_verts)
        center_y = (min_y + max_y) * 0.5
        ry = max((max_y - min_y) * 0.5, 0.02)
        # 若頭模包含脖子，改抓臉部前方 (y < center_y) 的最低點當下巴，避免被脖子拉低中心
        front_verts = [v for v in world_verts if v.y < center_y - ry * 0.1]
        min_z = min(v.z for v in front_verts) if front_verts else min(v.z for v in world_verts)

        center = Vector(((min_x + max_x) * 0.5, center_y, (min_z + max_z) * 0.5))
        rx = max((max_x - min_x) * 0.5, 0.02)
        rz = max((max_z - min_z) * 0.5, 0.02)

        for obj in targets:
            if obj.type == "CURVE":
                self._process_curve(obj, bvh, head_mat, head_inv, center, rx, ry, rz, max_z, settings.scalp_offset)
            elif obj.type == "MESH":
                self._process_mesh(obj, bvh, head_mat, head_inv, center, rx, ry, rz, max_z, settings.scalp_offset)

        self.report({"INFO"}, f"已完成 {len(targets)} 個髮片的上方貼頭平滑（安全帽化）！")
        return {"FINISHED"}


def _smooth_stroke(pts, iters=3):
    """對滑鼠手繪高密度點列做 1D Laplacian 去抖平滑（固定首尾端點）。"""
    if len(pts) < 3:
        return list(pts)
    cur = [p.copy() for p in pts]
    for _ in range(iters):
        nxt = [cur[0].copy()]
        for i in range(1, len(cur) - 1):
            nxt.append(cur[i].lerp((cur[i - 1] + cur[i + 1]) * 0.5, 0.5))
        nxt.append(cur[-1].copy())
        cur = nxt
    return cur


def _curvature_adaptive_z_samples(curves, z_top, z_bot, n_rings=12, curv_alpha=18.0):
    """
    依多條輪廓曲線的離散曲率 κ(z)，計算密度函數 ρ(z) = 1 + α * |κ(z)|，
    以累積分佈反演抽出 n_rings-1 層自適應高度 Z_k（轉折處自動加密、平坦處疏）。
    """
    n_bins = 128
    densities = [1.0] * n_bins
    z_span = max(z_top - z_bot, 1e-4)

    for pts in curves:
        if len(pts) < 3:
            continue
        for i in range(1, len(pts) - 1):
            v1 = pts[i] - pts[i - 1]
            v2 = pts[i + 1] - pts[i]
            l1, l2 = v1.length, v2.length
            if l1 < 1e-5 or l2 < 1e-5:
                continue
            cos_a = max(-1.0, min(1.0, v1.dot(v2) / (l1 * l2)))
            angle = math.acos(cos_a)  # 轉折角越大，曲率越高
            t = max(0.0, min(0.9999, (z_top - pts[i].z) / z_span))
            b = int(t * n_bins)
            densities[b] += curv_alpha * angle

    # 平滑密度分佈，避免相鄰層間距突變
    sm_dens = list(densities)
    for _ in range(3):
        tmp = list(sm_dens)
        for b in range(1, n_bins - 1):
            tmp[b] = 0.25 * densities[b - 1] + 0.5 * sm_dens[b] + 0.25 * sm_dens[b + 1]
        sm_dens = tmp

    cdf = [0.0]
    for d in sm_dens:
        cdf.append(cdf[-1] + d)
    total = cdf[-1]

    z_samples = []
    min_dz = z_span / (n_rings * 1.85)  # 最小層距限制，避免鼻尖兩條線擠在一起
    for k in range(1, n_rings):
        target = total * (k / n_rings)
        b = 0
        while b < n_bins - 1 and cdf[b + 1] < target:
            b += 1
        frac = (target - cdf[b]) / max(cdf[b + 1] - cdf[b], 1e-8)
        t = (b + frac) / n_bins
        zk = z_top - t * z_span
        if z_samples and (z_samples[-1] - zk) < min_dz:
            zk = z_samples[-1] - min_dz
        zk = max(z_bot + min_dz * 0.5, zk)
        z_samples.append(zk)
    return z_samples


def _split_closed_side_loop(loop_pts):
    """
    將一筆封閉框出的側臉迴圈，依最高點 (頭頂) 與最低點 (下巴) 拆成
    「前臉線 (front_curve)」與「後腦+下顎底線 (back_curve)」。
    """
    if len(loop_pts) < 4:
        return list(loop_pts), list(loop_pts)

    top_idx = max(range(len(loop_pts)), key=lambda i: loop_pts[i].z)
    bot_idx = min(range(len(loop_pts)), key=lambda i: loop_pts[i].z)

    n = len(loop_pts)
    # 沿兩個方向從 top_idx 走到 bot_idx
    arc_a = []
    idx = top_idx
    while True:
        arc_a.append(loop_pts[idx])
        if idx == bot_idx:
            break
        idx = (idx + 1) % n

    arc_b = []
    idx = top_idx
    while True:
        arc_b.append(loop_pts[idx])
        if idx == bot_idx:
            break
        idx = (idx - 1) % n

    # 平均 Y 較小（朝向 -Y 臉部前方）的那半邊是前臉；較大（朝向 +Y）的是後腦
    mean_y_a = sum(p.y for p in arc_a) / len(arc_a)
    mean_y_b = sum(p.y for p in arc_b) / len(arc_b)
    if mean_y_a <= mean_y_b:
        return arc_a, arc_b
    return arc_b, arc_a


def _resample_arc_curvature(pts, n_samples, curv_alpha=12.0):
    """依弧長＋曲率自適應重採樣一條 3D 曲線為 n_samples 個點（保留首尾端點）。"""
    if len(pts) < 2:
        return list(pts) * n_samples
    n = len(pts)
    weights = [0.0]
    for i in range(1, n):
        seg_len = (pts[i] - pts[i - 1]).length
        k_bonus = 0.0
        if i < n - 1:
            v1 = pts[i] - pts[i - 1]
            v2 = pts[i + 1] - pts[i]
            l1, l2 = v1.length, v2.length
            if l1 > 1e-5 and l2 > 1e-5:
                cos_a = max(-1.0, min(1.0, v1.dot(v2) / (l1 * l2)))
                k_bonus = curv_alpha * math.acos(cos_a) * seg_len
        weights.append(weights[-1] + seg_len + k_bonus)

    total = max(weights[-1], 1e-6)
    out = []
    for k in range(n_samples):
        target = total * (k / max(1, n_samples - 1))
        idx = 0
        while idx < n - 2 and weights[idx + 1] < target:
            idx += 1
        span = max(weights[idx + 1] - weights[idx], 1e-8)
        frac = max(0.0, min(1.0, (target - weights[idx]) / span))
        out.append(pts[idx].lerp(pts[idx + 1], frac))
    return out


def _sample_x_at_z(curve_pts, z_val):
    """依高度 Z 在正面半邊曲線 (x >= 0) 上插值取得半寬 r_x。"""
    if not curve_pts:
        return 0.0
    for i in range(len(curve_pts) - 1):
        a, b = curve_pts[i], curve_pts[i + 1]
        if (a.z >= z_val >= b.z) or (b.z >= z_val >= a.z):
            dz = b.z - a.z
            if abs(dz) < 1e-7:
                return abs(a.x)
            t = (z_val - a.z) / dz
            return abs(a.x + (b.x - a.x) * t)
    nearest = min(curve_pts, key=lambda p: abs(p.z - z_val))
    return abs(nearest.x)


def _sample_y_at_z(curve_pts, z_val):
    """依高度 Z 在側面曲線上插值取得 Y 深度。"""
    if not curve_pts:
        return 0.0
    for i in range(len(curve_pts) - 1):
        a, b = curve_pts[i], curve_pts[i + 1]
        if (a.z >= z_val >= b.z) or (b.z >= z_val >= a.z):
            dz = b.z - a.z
            if abs(dz) < 1e-7:
                return a.y
            t = (z_val - a.z) / dz
            return a.y + (b.y - a.y) * t
    nearest = min(curve_pts, key=lambda p: abs(p.z - z_val))
    return nearest.y


def _draw_loft_overlay(self, context):
    """在 3D 視窗繪製手繪描邊預覽線與對稱線。"""
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    gpu.state.line_width_set(3.0)

    def draw_pts(pts, color, closed=False):
        if len(pts) >= 2:
            draw_list = pts + [pts[0]] if closed else pts
            batch = batch_for_shader(shader, "LINE_STRIP", {"pos": [tuple(p) for p in draw_list]})
            shader.bind()
            shader.uniform_float("color", color)
            batch.draw(shader)

    if self.stage == 0:
        sm = _smooth_stroke(self.front_pts, 2) if len(self.front_pts) >= 3 else self.front_pts
        draw_pts(sm, (0.1, 0.95, 1.0, 0.95))
        mirrored = [Vector((-p.x, p.y, p.z)) for p in sm]
        draw_pts(mirrored, (0.1, 0.95, 1.0, 0.45))
    else:
        # 畫出正面基準頭頂與下巴高度線
        if len(self.front_pts) >= 2:
            z_top = max(p.z for p in self.front_pts)
            z_bot = min(p.z for p in self.front_pts)
            for zg in (z_top, z_bot):
                gbatch = batch_for_shader(shader, "LINE_STRIP", {"pos": [(0.0, -0.35, zg), (0.0, 0.35, zg)]})
                shader.bind()
                shader.uniform_float("color", (0.1, 0.95, 1.0, 0.45))
                gbatch.draw(shader)

        sm_s = _smooth_stroke(self.side_loop_pts, 2) if len(self.side_loop_pts) >= 3 else self.side_loop_pts
        draw_pts(sm_s, (1.0, 0.9, 0.1, 0.95), closed=(not self.drawing and len(sm_s) >= 3))

    gpu.state.line_width_set(1.0)
    gpu.state.blend_set("NONE")


class ANIME_OT_contour_loft_head(bpy.types.Operator):
    """手繪 2 筆重建頭模：正面畫半邊臉、側面一筆框出整個側臉，依曲率自適應採樣放樣並拉直格線"""
    bl_idname = "anime.contour_loft_head"
    bl_label = "三視圖手繪放樣建頭"
    bl_options = {"REGISTER", "UNDO"}

    _handle = None

    def _set_ortho_view(self, context, mode):
        rv3d = context.region_data
        rv3d.view_perspective = "ORTHO"
        if mode == "FRONT":
            rv3d.view_rotation = Euler((math.pi / 2.0, 0.0, 0.0)).to_quaternion()
        elif mode == "SIDE":
            rv3d.view_rotation = Euler((math.pi / 2.0, 0.0, math.pi / 2.0)).to_quaternion()
        rv3d.update()

    def _mouse_to_plane(self, context, mx, my, plane_type):
        region = context.region
        rv3d = context.region_data
        ref_z = 1.48
        if self.front_pts:
            ref_z = sum(p.z for p in self.front_pts) / len(self.front_pts)
        pt = view3d_utils.region_2d_to_location_3d(region, rv3d, (mx, my), Vector((0.0, 0.0, ref_z)))
        if plane_type == "FRONT":
            return Vector((abs(pt.x), 0.0, pt.z))
        return Vector((0.0, pt.y, pt.z))

    def _update_header(self, context):
        if self.stage == 0:
            context.area.header_text_set(
                "手繪放樣 [1/2 正面] | 左鍵按住一筆畫出半邊臉 (頭頂→下巴) | 右鍵: 重畫 | Enter: 下一步(側臉) | Esc: 取消"
            )
        else:
            context.area.header_text_set(
                "手繪放樣 [2/2 側臉] | 左鍵按住一筆框出整個側臉 (不含脖子) | 右鍵: 重畫 | Enter: 曲率採樣＋放樣拉直! | Esc: 取消"
            )

    def _cleanup(self, context):
        if ANIME_OT_contour_loft_head._handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(ANIME_OT_contour_loft_head._handle, "WINDOW")
            ANIME_OT_contour_loft_head._handle = None
        if context.area:
            context.area.header_text_set(None)
            context.area.tag_redraw()

    def _build_loft_mesh(self, context):
        f_curve = _smooth_stroke(self.front_pts, 4)
        f_curve[0].x = 0.0
        f_curve[-1].x = 0.0

        s_loop = _smooth_stroke(self.side_loop_pts, 3)
        sf_curve, sb_curve = _split_closed_side_loop(s_loop)

        z_top = max(p.z for p in f_curve)
        z_bot = min(p.z for p in f_curve)
        if z_top - z_bot < 0.02:
            return None

        # 1) 依弧長＋曲率自適應分別採樣前臉線與後腦線
        # 關鍵修正：後腦線 sb_curve 原本一路繞回下巴尖，所以把後 28% (下巴底線) 截掉，
        # 讓 sb_rings[-1] 停在「耳後／後頸上緣」，這樣最後一環才不會全部擠進下巴尖變成細針！
        n_rings = 11
        n_half_cols = 8  # 含 Mirror 共 16 邊環
        nape_end_idx = max(3, int(len(sb_curve) * 0.72))
        sb_head_only = sb_curve[:nape_end_idx]

        sf_samp = _resample_arc_curvature(sf_curve, n_rings + 1, curv_alpha=8.0)
        sb_samp = _resample_arc_curvature(sb_head_only, n_rings + 1, curv_alpha=4.0)

        # 略過第 0 點（最頂端留給 4x4 Quad Cap），取第 1..n_rings 層
        sf_rings = sf_samp[1:]
        sb_rings = sb_samp[1:]

        # 濾出平滑臉部基準線 (移除鼻尖局部突起，僅在正中間加鼻尖)
        raw_yf = [p.y for p in sf_rings]
        base_yf = list(raw_yf)
        for _ in range(6):
            tmp = list(base_yf)
            for idx in range(1, len(base_yf) - 1):
                avg_nb = 0.5 * (base_yf[idx - 1] + base_yf[idx + 1])
                tmp[idx] = max(base_yf[idx], avg_nb) if base_yf[idx] < avg_nb else 0.5 * (base_yf[idx] + avg_nb)
            base_yf = tmp

        bm = bmesh.new()
        rings = []
        z_span = max(z_top - z_bot, 1e-4)

        for idx in range(len(sf_rings)):
            pf = sf_rings[idx]
            pb = sb_rings[idx]
            # 確保後腦至少比前臉靠後 6mm
            yf_base = base_yf[idx]
            yb = max(pb.y, yf_base + 0.006)
            zf, zb = pf.z, pb.z
            nose_bump = min(0.0, pf.y - yf_base)

            # 在該傾斜層的平均高度查詢正面臉寬，最底層保留下顎寬度不縮成針尖
            z_avg = 0.5 * (zf + zb)
            rx = max(0.012, _sample_x_at_z(f_curve, z_avg))

            y_mid = yf_base * 0.52 + yb * 0.48
            ry_front = max(0.004, y_mid - yf_base)
            ry_back = max(0.004, yb - y_mid)

            h_frac = (zf - z_bot) / z_span
            jaw_t = max(0.0, min(1.0, (0.48 - h_frac) / 0.48))

            ring = []
            for j in range(n_half_cols + 1):
                phi = math.pi * (j / n_half_cols)
                c = math.cos(phi)
                s = math.sin(phi)
                # 傾斜高度：前額/下巴 (phi=0) 走 zf，後腦/後頸 (phi=pi) 走 zb
                w_front = 0.5 * (1.0 + c)
                z_val = zf * w_front + zb * (1.0 - w_front)

                if phi <= math.pi * 0.5:
                    y_shape = c * (1.0 - 0.50 * jaw_t) + (c * c) * (0.50 * jaw_t)
                    x = rx * s
                    y = y_mid - ry_front * y_shape + nose_bump * (c ** 6)
                else:
                    x = rx * s
                    y = y_mid - ry_back * c

                if j == 0 or j == n_half_cols:
                    x = 0.0
                ring.append(bm.verts.new(Vector((x, y, z_val))))
            rings.append(ring)

        # 2) 把垂直經線稍微拉直均勻（保持外輪廓與 X=0 不動）
        for _ in range(2):
            for r_idx in range(1, len(rings) - 1):
                for j in range(1, n_half_cols):
                    if j == n_half_cols // 2:
                        continue
                    v_cur = rings[r_idx][j]
                    v_up = rings[r_idx - 1][j]
                    v_dn = rings[r_idx + 1][j]
                    avg_pt = v_up.co.lerp(v_dn.co, 0.5)
                    v_cur.co = v_cur.co.lerp(avg_pt, 0.30)

        # 3) 頭頂用 2x4 全四邊形網格封頂 (Quad Grid Cap)
        def add_quad_top_cap(ring_verts, target_z):
            g = [[None] * 5 for _ in range(3)]
            g[0][0], g[1][0], g[2][0] = ring_verts[0], ring_verts[1], ring_verts[2]
            g[2][1], g[2][2], g[2][3], g[2][4] = ring_verts[3], ring_verts[4], ring_verts[5], ring_verts[6]
            g[1][4], g[0][4] = ring_verts[7], ring_verts[8]

            for row in (1, 2, 3):
                t_row = row / 4.0
                p_c = g[0][0].co.lerp(g[0][4].co, t_row)
                dome = math.sin(math.pi * t_row)
                p_c.x = 0.0
                p_c.z = p_c.z + (target_z - p_c.z) * (0.75 * dome)
                g[0][row] = bm.verts.new(p_c)

                p_in = p_c.lerp(g[2][row].co, 0.5)
                p_in.z = p_in.z + (target_z - p_in.z) * (0.45 * dome)
                g[1][row] = bm.verts.new(p_in)

            for c in range(2):
                for r in range(4):
                    bm.faces.new((g[c][r], g[c + 1][r], g[c + 1][r + 1], g[c][r + 1]))

        add_quad_top_cap(rings[0], z_top)

        # 4) 千咲式下顎收斂 → 圓柱形脖子接孔（脖子位在耳後～下顎後方，絕不頂在下巴尖上）
        jaw_ring = rings[-1]
        neck_yc = jaw_ring[0].co.y * 0.25 + jaw_ring[-1].co.y * 0.75
        neck_z = jaw_ring[-1].co.z - 0.015
        neck_rx = max(0.030, min(0.042, jaw_ring[n_half_cols // 2].co.x * 0.65))
        neck_ry = neck_rx * 1.05

        under_chin_ring = []
        neck_top_ring = []
        neck_bot_ring = []
        for j in range(n_half_cols + 1):
            phi = math.pi * (j / n_half_cols)
            nx = neck_rx * math.sin(phi)
            ny = neck_yc - neck_ry * math.cos(phi)
            if j == 0 or j == n_half_cols:
                nx = 0.0
            p_neck_top = Vector((nx, ny, neck_z))
            p_under = jaw_ring[j].co.lerp(p_neck_top, 0.55)
            p_under.z = jaw_ring[j].co.z * 0.4 + neck_z * 0.6
            if j == 0 or j == n_half_cols:
                p_under.x = 0.0
            under_chin_ring.append(bm.verts.new(p_under))
            neck_top_ring.append(bm.verts.new(p_neck_top))
            neck_bot_ring.append(bm.verts.new(Vector((nx, ny, neck_z - 0.055))))

        rings.append(under_chin_ring)
        rings.append(neck_top_ring)
        rings.append(neck_bot_ring)

        for r_idx in range(len(rings) - 1):
            r_up = rings[r_idx]
            r_dn = rings[r_idx + 1]
            for j in range(n_half_cols):
                bm.faces.new((r_up[j], r_dn[j], r_dn[j + 1], r_up[j + 1]))

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])

        mesh = bpy.data.meshes.new("Anime_Head_Lofted")
        bm.to_mesh(mesh)
        bm.free()

        for poly in mesh.polygons:
            poly.use_smooth = True

        obj = bpy.data.objects.new("Anime_Head_Lofted", mesh)
        context.collection.objects.link(obj)

        mirror = obj.modifiers.new(name="Mirror", type="MIRROR")
        mirror.use_axis = (True, False, False)
        mirror.use_clip = True
        mirror.merge_threshold = 0.001

        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        context.view_layer.objects.active = obj

        context.scene.anime_hair_settings.head_object = obj
        return obj

    def invoke(self, context, event):
        if context.area.type != "VIEW_3D":
            return {"CANCELLED"}
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        self.stage = 0
        self.drawing = False
        self.front_pts = []
        self.side_loop_pts = []

        self._set_ortho_view(context, "FRONT")
        ANIME_OT_contour_loft_head._handle = bpy.types.SpaceView3D.draw_handler_add(
            _draw_loft_overlay, (self, context), "WINDOW", "POST_VIEW"
        )
        self._update_header(context)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        context.area.tag_redraw()

        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            return {"PASS_THROUGH"}

        if event.type == "LEFTMOUSE":
            plane = "FRONT" if self.stage == 0 else "SIDE"
            if event.value == "PRESS":
                self.drawing = True
                pt = self._mouse_to_plane(context, event.mouse_region_x, event.mouse_region_y, plane)
                if self.stage == 0:
                    pt.x = 0.0
                    self.front_pts = [pt]
                else:
                    self.side_loop_pts = [pt]
                return {"RUNNING_MODAL"}
            elif event.value == "RELEASE" and self.drawing:
                self.drawing = False
                if self.stage == 0 and len(self.front_pts) >= 2:
                    self.front_pts[-1].x = 0.0
                return {"RUNNING_MODAL"}

        if event.type == "MOUSEMOVE" and self.drawing:
            plane = "FRONT" if self.stage == 0 else "SIDE"
            pt = self._mouse_to_plane(context, event.mouse_region_x, event.mouse_region_y, plane)
            target_list = self.front_pts if self.stage == 0 else self.side_loop_pts
            if not target_list or (pt - target_list[-1]).length > 0.0025:
                target_list.append(pt)
            return {"RUNNING_MODAL"}

        if event.type in {"RIGHTMOUSE", "BACK_SPACE"} and event.value == "PRESS":
            if self.stage == 0:
                self.front_pts = []
            else:
                self.side_loop_pts = []
            return {"RUNNING_MODAL"}

        if event.type in {"RET", "NUMPAD_ENTER", "SPACE"} and event.value == "PRESS":
            if self.stage == 0:
                if len(self.front_pts) < 4:
                    self.report({"WARNING"}, "請用左鍵按住一筆畫出正面半邊臉輪廓")
                    return {"RUNNING_MODAL"}
                self.stage = 1
                self._set_ortho_view(context, "SIDE")
                self._update_header(context)
                return {"RUNNING_MODAL"}
            else:
                if len(self.side_loop_pts) < 6:
                    self.report({"WARNING"}, "請用左鍵按住一筆框出整個側臉封閉圈")
                    return {"RUNNING_MODAL"}
                self._cleanup(context)
                obj = self._build_loft_mesh(context)
                self._set_ortho_view(context, "FRONT")
                if obj:
                    self.report({"INFO"}, f"已完成曲率自適應放樣並生成 {obj.name}！")
                return {"FINISHED"}

        if event.type == "ESC" and event.value == "PRESS":
            self._cleanup(context)
            self.report({"INFO"}, "已取消手繪放樣")
            return {"CANCELLED"}

        return {"RUNNING_MODAL"}


class ANIME_OT_pick_head_bounds(bpy.types.Operator):
    """在正視圖依序點選 2 點（第1下：頭頂、第2下：下巴尖），精準鎖定頭部上下範圍"""
    bl_idname = "anime.pick_head_bounds"
    bl_label = "點選頭頂與下巴 (2點)"
    bl_options = {"REGISTER", "UNDO"}

    def _ray_to_y0_z(self, context, mx, my):
        from bpy_extras import view3d_utils
        region = context.region
        rv3d = context.region_data
        pt = view3d_utils.region_2d_to_location_3d(region, rv3d, (mx, my), Vector((0.0, 0.0, 1.45)))
        return pt.z

    def invoke(self, context, event):
        if context.area.type != "VIEW_3D":
            return {"CANCELLED"}
        self.clicks = []
        context.area.header_text_set("點選頭部範圍 | 第 1 下左鍵: 點「頭頂」 | 第 2 下左鍵: 點「下巴尖」 | Esc: 取消")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            return {"PASS_THROUGH"}
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            z_val = self._ray_to_y0_z(context, event.mouse_region_x, event.mouse_region_y)
            self.clicks.append(z_val)
            if len(self.clicks) == 1:
                context.area.header_text_set(f"已記錄第 1 點 (Z={z_val:.3f}) | 第 2 下左鍵: 請點「下巴尖」 | Esc: 取消")
                return {"RUNNING_MODAL"}
            else:
                z_top = max(self.clicks[0], self.clicks[1])
                z_chin = min(self.clicks[0], self.clicks[1])
                s = context.scene.anime_hair_settings
                s.head_z_top = z_top
                s.head_z_chin = z_chin
                context.area.header_text_set(None)
                self.report({"INFO"}, f"已鎖定頭部範圍：下巴 Z={z_chin:.3f} ~ 頭頂 Z={z_top:.3f}")
                return {"FINISHED"}
        if event.type == "ESC" and event.value == "PRESS":
            context.area.header_text_set(None)
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}


class ANIME_OT_align_to_refs(bpy.types.Operator):
    """依 Ref_Front / Ref_Side 三視圖做分層水平掃描線對齊，並以切平面 Laplacian 平滑維持均勻四邊形"""
    bl_idname = "anime.align_to_refs"
    bl_label = "三視圖自動對齊 + 拓樸鬆弛"
    bl_options = {"REGISTER", "UNDO"}

    align_mode: bpy.props.EnumProperty(
        name="偵測模式",
        items=[
            ("SKULL_SMART", "智慧頭殼 (膚色+髮緣內縮)", "臉部抓膚色邊界、頭頂/後腦抓髮緣內縮成頭殼"),
            ("ALPHA", "外輪廓 (全身/衣服/頭髮)", "直接抓去背圖的 Alpha 外輪廓"),
            ("SKIN", "純膚色", "僅抓膚色像素邊界"),
        ],
        default="SKULL_SMART",
    )
    hair_inset: bpy.props.FloatProperty(
        name="髮緣內縮比例",
        default=0.88,
        min=0.70,
        max=1.00,
        description="頭頂與後腦勺從頭髮外輪廓往內縮成頭殼的比例",
    )
    strength: bpy.props.FloatProperty(
        name="對齊強度",
        default=1.0,
        min=0.1,
        max=1.0,
    )
    relax_iters: bpy.props.IntProperty(
        name="切平面鬆弛次數",
        default=3,
        min=0,
        max=10,
        description="固定輪廓後，沿表面切平面做 Laplacian 平滑讓格子均勻",
    )

    @staticmethod
    def _extract_image_masks(empty_obj):
        img = empty_obj.data
        w, h = img.size
        if w == 0 or h == 0:
            return None
        # Blender pixels 為 bottom-to-top RGBA float array
        px = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
        alpha_mask = px[:, :, 3] > 0.35
        r, g, b = px[:, :, 0], px[:, :, 1], px[:, :, 2]
        skin_mask = alpha_mask & (r > 0.55) & ((r - g) > 0.04) & ((r - b) > 0.07)

        max_dim = float(max(w, h))
        size = empty_obj.empty_display_size
        disp_w = size * (w / max_dim)
        disp_h = size * (h / max_dim)
        off_x, off_y = empty_obj.empty_image_offset
        return {
            "w": w,
            "h": h,
            "alpha": alpha_mask,
            "skin": skin_mask,
            "disp_w": disp_w,
            "disp_h": disp_h,
            "off_x": off_x,
            "off_y": off_y,
            "mat": empty_obj.matrix_world.copy(),
        }

    @staticmethod
    def _build_smoothed_profile(info, mode, hair_inset, z_chin=None, z_top=None):
        """預先計算並以單調凸包絡 (Monotonic Envelope) 平滑每個 pixel row 的水平目標邊界，保證零凹陷。"""
        h, w = info["h"], info["w"]
        c_mins = np.full(h, np.nan, dtype=np.float32)
        c_maxs = np.full(h, np.nan, dtype=np.float32)

        loc_z = info["mat"].translation.z
        def row_to_z(r):
            return loc_z + (r / max(1, h - 1) + info["off_y"]) * info["disp_h"]

        for r in range(h):
            rz = row_to_z(r)
            if z_chin is not None and z_top is not None:
                if rz < z_chin - 0.005 or rz > z_top + 0.005:
                    continue

            a_cols = np.where(info["alpha"][r])[0]
            if len(a_cols) < 2:
                continue
            a_min, a_max = float(a_cols.min()), float(a_cols.max())
            a_mid = 0.5 * (a_min + a_max)
            in_min = a_mid + (a_min - a_mid) * hair_inset
            in_max = a_mid + (a_max - a_mid) * hair_inset

            s_cols = np.where(info["skin"][r])[0]
            if mode == "ALPHA":
                c_mins[r], c_maxs[r] = a_min, a_max
            elif mode == "SKIN":
                if len(s_cols) >= 2:
                    c_mins[r], c_maxs[r] = float(s_cols.min()), float(s_cols.max())
            else:  # SKULL_SMART
                # 下半臉 (下巴到眼睛高度 48%) 嚴格抓膚色，絕不抓到後面長髮！
                frac_h = 0.5 if (z_chin is None or z_top is None or z_top <= z_chin) else (rz - z_chin) / (z_top - z_chin)
                if frac_h < 0.48:
                    if len(s_cols) >= 2:
                        c_mins[r], c_maxs[r] = float(s_cols.min()), float(s_cols.max())
                else:
                    c_mins[r], c_maxs[r] = in_min, in_max

        valid = ~np.isnan(c_mins)
        if valid.sum() < 2:
            return None

        idx = np.arange(h)
        c_mins = np.interp(idx, idx[valid], c_mins[valid])
        c_maxs = np.interp(idx, idx[valid], c_maxs[valid])

        v_indices = np.where(valid)[0]
        r_min, r_max = int(v_indices.min()), int(v_indices.max())

        if mode == "SKULL_SMART":
            widths = c_maxs - c_mins
            mids = 0.5 * (c_mins + c_maxs)
            search_lo = r_min + int((r_max - r_min) * 0.45)
            peak_r = search_lo + int(np.argmax(widths[search_lo:r_max + 1]))

            env_w = widths.copy()
            env_w[r_min:peak_r + 1] = np.maximum.accumulate(widths[r_min:peak_r + 1])
            env_w[peak_r:r_max + 1] = np.maximum.accumulate(widths[peak_r:r_max + 1][::-1])[::-1]

            c_mins = mids - 0.5 * env_w
            c_maxs = mids + 0.5 * env_w

        k = 13
        kernel = np.ones(k, dtype=np.float32) / k
        pad = k // 2
        c_mins_sm = np.convolve(np.pad(c_mins, pad, mode="edge"), kernel, mode="valid")
        c_maxs_sm = np.convolve(np.pad(c_maxs, pad, mode="edge"), kernel, mode="valid")

        return {
            "r_min": r_min,
            "r_max": r_max,
            "c_mins": c_mins_sm,
            "c_maxs": c_maxs_sm,
            "info": info,
        }

    @staticmethod
    def _sample_profile_bounds(prof, world_z):
        """依 world_z 線性內插平滑後的邊界世界座標。"""
        if prof is None:
            return None
        info = prof["info"]
        loc_z = info["mat"].translation.z
        v_norm = (world_z - loc_z) / info["disp_h"] - info["off_y"]
        v_norm = max(0.0, min(1.0, v_norm))
        row_f = max(float(prof["r_min"]), min(float(prof["r_max"]), v_norm * (info["h"] - 1)))

        r0 = int(math.floor(row_f))
        r1 = min(info["h"] - 1, r0 + 1)
        frac = row_f - r0
        c0 = prof["c_mins"][r0] * (1.0 - frac) + prof["c_mins"][r1] * frac
        c1 = prof["c_maxs"][r0] * (1.0 - frac) + prof["c_maxs"][r1] * frac

        u0 = c0 / max(1, info["w"] - 1)
        u1 = c1 / max(1, info["w"] - 1)
        lx0 = (u0 + info["off_x"]) * info["disp_w"]
        lx1 = (u1 + info["off_x"]) * info["disp_w"]
        return info["mat"] @ Vector((lx0, 0.0, 0.0)), info["mat"] @ Vector((lx1, 0.0, 0.0))

    def execute(self, context):
        obj = context.active_object
        if obj is None or obj.type != "MESH":
            self.report({"WARNING"}, "請先選取要對齊的 Mesh 物件")
            return {"CANCELLED"}

        ref_front = bpy.data.objects.get("Ref_Front")
        ref_side = bpy.data.objects.get("Ref_Side")
        if ref_front is None and ref_side is None:
            self.report({"WARNING"}, "場景中找不到 Ref_Front 或 Ref_Side 參考圖")
            return {"CANCELLED"}

        settings = context.scene.anime_hair_settings
        z_chin = settings.head_z_chin if self.align_mode == "SKULL_SMART" else None
        z_top = settings.head_z_top if self.align_mode == "SKULL_SMART" else None

        front_info = self._extract_image_masks(ref_front) if ref_front else None
        side_info = self._extract_image_masks(ref_side) if ref_side else None
        front_prof = self._build_smoothed_profile(front_info, self.align_mode, self.hair_inset, z_chin, z_top) if front_info else None
        side_prof = self._build_smoothed_profile(side_info, self.align_mode, self.hair_inset, z_chin, z_top) if side_info else None

        prev_mode = context.mode
        if prev_mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.normal_update()

        mat_w = obj.matrix_world.copy()
        mat_inv = mat_w.inverted()

        world_pts = [mat_w @ v.co for v in bm.verts]
        has_mirror = any(m.type == "MIRROR" for m in obj.modifiers)

        # 0) 智慧頭殼模式下，精準對齊使用者點選的「下巴 Z <-> 頭頂 Z」
        if self.align_mode == "SKULL_SMART" and world_pts:
            cur_z_min = min(p.z for p in world_pts)
            cur_z_max = max(p.z for p in world_pts)
            cur_z_span = cur_z_max - cur_z_min
            target_z_min = settings.head_z_chin
            target_z_max = settings.head_z_top
            if cur_z_span > 1e-4 and target_z_max > target_z_min + 0.05:
                for i, p in enumerate(world_pts):
                    tz = (p.z - cur_z_min) / cur_z_span
                    new_z = target_z_min + tz * (target_z_max - target_z_min)
                    world_pts[i].z = p.z + (new_z - p.z) * self.strength

        z_tol = 0.018
        new_world = [p.copy() for p in world_pts]
        pinned_outer = [False] * len(bm.verts)
        cur_z_min_w = min(p.z for p in world_pts)
        cur_z_max_w = max(p.z for p in world_pts)

        for i, wp in enumerate(world_pts):
            # 頭頂與下巴尖端極點釘死，確保不會在鬆弛時塌陷成 M 字凹洞
            if wp.z >= cur_z_max_w - 0.005 or wp.z <= cur_z_min_w + 0.005:
                pinned_outer[i] = True

            band = [p for p in world_pts if abs(p.z - wp.z) <= z_tol]
            if not band:
                band = [wp]

            # 1) 正面 X 對齊 (對稱於 X=0)
            if front_prof is not None:
                bounds = self._sample_profile_bounds(front_prof, wp.z)
                if bounds is not None:
                    p0, p1 = bounds
                    target_half_x = max(abs(p0.x), abs(p1.x), 0.5 * abs(p1.x - p0.x))
                    cur_max_x = max((abs(p.x) for p in band), default=0.0)
                    if cur_max_x > 1e-4:
                        ratio_x = target_half_x / cur_max_x
                        target_x = wp.x * ratio_x
                        new_world[i].x = wp.x + (target_x - wp.x) * self.strength
                        # 只釘住中段外輪廓，最頂部讓它自然圓潤過渡
                        if abs(wp.x) / cur_max_x > 0.85 and wp.z < cur_z_max_w - 0.02:
                            pinned_outer[i] = True

            # 2) 側面 Y 對齊 (前緣 y_min 到後腦 y_max)
            if side_prof is not None:
                bounds = self._sample_profile_bounds(side_prof, wp.z)
                if bounds is not None:
                    p0, p1 = bounds
                    ty_min = min(p0.y, p1.y)
                    ty_max = max(p0.y, p1.y)
                    cur_y_min = min(p.y for p in band)
                    cur_y_max = max(p.y for p in band)
                    cur_span = cur_y_max - cur_y_min
                    if cur_span > 1e-4:
                        t_y = (wp.y - cur_y_min) / cur_span
                        target_y = ty_min + t_y * (ty_max - ty_min)
                        new_world[i].y = wp.y + (target_y - wp.y) * self.strength
                        if t_y < 0.12 or t_y > 0.88:
                            pinned_outer[i] = True

        # 3) 切平面 Laplacian 鬆弛（鎖定外輪廓；中線僅鎖 X=0，允許 Y/Z 一起順滑避免頭頂凹陷）
        for i, v in enumerate(bm.verts):
            v.co = mat_inv @ new_world[i]
            if has_mirror and abs(v.co.x) < 1e-4:
                v.co.x = 0.0

        bm.normal_update()
        for _ in range(self.relax_iters):
            deltas = {}
            for i, v in enumerate(bm.verts):
                if pinned_outer[i] or not v.link_edges:
                    continue
                avg = sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges)
                delta = (avg - v.co) * 0.45
                n = v.normal
                if n.length_squared > 1e-8:
                    delta -= n * delta.dot(n)
                if has_mirror and abs(v.co.x) < 1e-4:
                    delta.x = 0.0
                deltas[i] = delta
            for i, d in deltas.items():
                bm.verts[i].co += d
            bm.normal_update()

        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()

        if prev_mode == "EDIT_MESH":
            bpy.ops.object.mode_set(mode="EDIT")

        self.report({"INFO"}, f"已完成 {obj.name} 的三視圖掃描對齊與切平面鬆弛！")
        return {"FINISHED"}


class ANIME_PT_main_panel(bpy.types.Panel):
    bl_label = "二游建模助手"
    bl_idname = "ANIME_PT_main_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "二游建模"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.anime_hair_settings

        box1 = layout.box()
        box1.label(text="1. 起手造型", icon="MESH_UVSPHERE")
        col1 = box1.column(align=True)
        col1.scale_y = 1.25
        col1.operator("anime.contour_loft_head", icon="SURFACE_NCURVE")
        col1.operator("anime.create_head_blockout", icon="MOD_MIRROR")
        col1.operator("anime.create_hair_strand", icon="CURVE_BEZCURVE")

        box4 = layout.box()
        box4.label(text="2. 千咲流基礎髮殼 + 剪髮", icon="OUTLINER_OB_CURVES")
        box4.prop(settings, "head_object")
        col4 = box4.column(align=True)
        col4.prop(settings, "bangs_drop")
        col4.prop(settings, "back_length")
        col4.prop(settings, "scalp_offset")
        col4.prop(settings, "hair_thickness")
        col4.prop(settings, "slit_width")
        row4 = box4.row(align=True)
        row4.scale_y = 1.25
        row4.operator("anime.auto_generate_hair", icon="SHADERFX")
        row4.operator("anime.clear_auto_hair", text="", icon="TRASH")
        box4.operator("anime.smooth_hair_crown", icon="SMOOTHCURVE")

        box2 = layout.box()
        box2.label(text="3. 三渲二與描邊", icon="SHADING_RENDERED")
        col2 = box2.column(align=True)
        col2.scale_y = 1.2
        col2.operator("anime.apply_toon_shader", icon="MATERIAL")
        col2.operator("anime.toggle_outline", icon="MOD_SOLIDIFY")

        box3 = layout.box()
        box3.label(text="4. 觀察、對齊與清理", icon="VIEWZOOM")
        col3 = box3.column(align=True)
        row_z = col3.row(align=True)
        row_z.prop(settings, "head_z_top", text="頂Z")
        row_z.prop(settings, "head_z_chin", text="巴Z")
        col3.operator("anime.pick_head_bounds", icon="EYEDROPPER")
        col3.operator("anime.align_to_refs", icon="ALIGN_CENTER")
        col3.operator("anime.toggle_armatures", icon="ARMATURE_DATA")
        col3.operator("anime.toggle_wireframe", icon="SHADING_WIRE")
        col3.operator("anime.tris_to_quads", icon="MOD_REMESH")


classes = (
    AnimeHairSettings,
    ANIME_OT_contour_loft_head,
    ANIME_OT_create_head_blockout,
    ANIME_OT_create_hair_strand,
    ANIME_OT_auto_generate_hair,
    ANIME_OT_clear_auto_hair,
    ANIME_OT_smooth_hair_crown,
    ANIME_OT_apply_toon_shader,
    ANIME_OT_toggle_outline,
    ANIME_OT_toggle_armatures,
    ANIME_OT_tris_to_quads,
    ANIME_OT_toggle_wireframe,
    ANIME_OT_pick_head_bounds,
    ANIME_OT_align_to_refs,
    ANIME_PT_main_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.anime_hair_settings = bpy.props.PointerProperty(type=AnimeHairSettings)


def unregister():
    if hasattr(bpy.types.Scene, "anime_hair_settings"):
        del bpy.types.Scene.anime_hair_settings
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
