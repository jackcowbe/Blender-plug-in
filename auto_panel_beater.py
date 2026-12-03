bl_info = {
    "name": "Auto Panel Beater (自動板金修復)",
    "author": "Custom Tool",
    "version": (1, 0, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar (N) > 板金修復",
    "description": "自動偵測網格局部高頻凹凸並以 Taubin 體積保留平滑進行板金修復",
    "category": "Mesh",
}

import bpy
import bmesh
from mathutils import Vector


def _taubin_step(bm, target_indices, factor, pin_x_zero=True):
    """對目標頂點執行單次位移：往鄰居平均位置移動 factor 比例（正=平滑，負=膨脹）。"""
    deltas = {}
    for idx in target_indices:
        v = bm.verts[idx]
        if not v.link_edges:
            continue
        # 邊界點不動，避免接縫或輪廓邊緣內縮
        if v.is_boundary and not (pin_x_zero and abs(v.co.x) < 1e-4):
            continue

        avg = sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges)
        delta = (avg - v.co) * factor

        # 若位於 Mirror 中線 (X ≈ 0)，鎖定 X 軸不偏移，避免中心裂開
        if pin_x_zero and abs(v.co.x) < 1e-4:
            delta.x = 0.0

        deltas[idx] = delta

    for idx, delta in deltas.items():
        bm.verts[idx].co += delta


def _detect_bumpy_verts(bm, sensitivity):
    """
    利用離散二階微分（法線方向 Laplacian 偏差）與鄰域符號反轉，
    找出局部高頻凹凸的頂點索引。
    """
    bm.normal_update()
    n_offsets = {}
    for v in bm.verts:
        if not v.link_edges:
            n_offsets[v.index] = 0.0
            continue
        avg = sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges)
        n_offsets[v.index] = (v.co - avg).dot(v.normal)

    # 計算全域偏移標準差，作為自動門檻基準
    vals = [abs(x) for x in n_offsets.values() if x != 0.0]
    if not vals:
        return set()
    mean_abs = sum(vals) / len(vals)
    # sensitivity 越高，門檻越低（抓更多點）
    threshold = mean_abs / max(sensitivity, 0.1)

    bumpy = set()
    for v in bm.verts:
        if not v.link_edges:
            continue
        cur = n_offsets[v.index]
        # 條件 1：法線偏差超過門檻
        # 條件 2：與鄰居存在曲率正負交替（波浪狀凹凸）且有一定幅度
        has_wave = any(
            cur * n_offsets[e.other_vert(v).index] < 0.0
            for e in v.link_edges
        )
        if abs(cur) > threshold or (has_wave and abs(cur) > threshold * 0.5):
            bumpy.add(v.index)

    # 往外擴張 1 圈鄰居，讓過渡更自然
    expanded = set(bumpy)
    for idx in bumpy:
        for e in bm.verts[idx].link_edges:
            expanded.add(e.other_vert(bm.verts[idx]).index)
    return expanded


class MESH_OT_auto_panel_beat(bpy.types.Operator):
    """自動偵測網格凹凸並使用保留體積演算法敲平"""
    bl_idname = "mesh.auto_panel_beat"
    bl_label = "一鍵板金敲平"
    bl_options = {'REGISTER', 'UNDO'}

    auto_detect: bpy.props.BoolProperty(
        name="自動偵測凹凸區域",
        description="只修復曲率突變的高頻凹凸點；取消勾選則處理全部（或目前選取的）頂點",
        default=True,
    )
    sensitivity: bpy.props.FloatProperty(
        name="偵測靈敏度",
        description="數值越高，越微小的凹凸也會被納入修復",
        default=1.2,
        min=0.2,
        max=5.0,
    )
    iterations: bpy.props.IntProperty(
        name="敲平次數",
        description="Taubin 交替平滑的疊代次數",
        default=15,
        min=1,
        max=100,
    )
    strength: bpy.props.FloatProperty(
        name="力道 (λ)",
        description="每次平滑的步長",
        default=0.5,
        min=0.05,
        max=0.9,
    )
    clean_mesh: bpy.props.BoolProperty(
        name="執行前自動健檢清理",
        description="合併重複點、刪除孤立點、清除自訂法線並開啟 Mirror Clipping",
        default=True,
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        orig_mode = obj.mode

        # 檢查是否有 Mirror 修改器並開啟 Clipping
        has_mirror_x = False
        for mod in obj.modifiers:
            if mod.type == 'MIRROR' and mod.use_axis[0]:
                has_mirror_x = True
                if self.clean_mesh:
                    mod.use_clip = True

        if self.clean_mesh and obj.data.has_custom_normals:
            if orig_mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            bpy.ops.mesh.customdata_custom_splitnormals_clear()

        if orig_mode != 'EDIT':
            bpy.ops.object.mode_set(mode='EDIT')

        me = obj.data
        bm = bmesh.from_edit_mesh(me)
        bm.verts.ensure_lookup_table()

        if self.clean_mesh:
            bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-4)
            loose = [v for v in bm.verts if not v.link_edges]
            if loose:
                bmesh.ops.delete(bm, geom=loose, context='VERTS')
            bm.verts.ensure_lookup_table()

        selected_indices = {v.index for v in bm.verts if v.select}
        if orig_mode == 'EDIT' and selected_indices:
            candidate_indices = selected_indices
        else:
            candidate_indices = {v.index for v in bm.verts}

        if self.auto_detect:
            bumpy = _detect_bumpy_verts(bm, self.sensitivity)
            target_indices = candidate_indices & bumpy
        else:
            target_indices = candidate_indices

        if not target_indices:
            self.report({'INFO'}, "沒有偵測到需要修復的凹凸頂點")
            if orig_mode != 'EDIT':
                bpy.ops.object.mode_set(mode=orig_mode)
            return {'FINISHED'}

        # Taubin 平滑：先正係數 λ 平滑，再負係數 μ 補償體積
        lam = self.strength
        mu = -(lam + 0.02)
        for _ in range(self.iterations):
            _taubin_step(bm, target_indices, lam, pin_x_zero=has_mirror_x)
            _taubin_step(bm, target_indices, mu, pin_x_zero=has_mirror_x)

        bm.normal_update()
        bmesh.update_edit_mesh(me)

        if orig_mode != 'EDIT':
            bpy.ops.object.mode_set(mode=orig_mode)

        self.report({'INFO'}, f"板金修復完成：共處理 {len(target_indices)} 個頂點")
        return {'FINISHED'}


class VIEW3D_PT_auto_panel_beater(bpy.types.Panel):
    bl_label = "自動板金修復"
    bl_idname = "VIEW3D_PT_auto_panel_beater"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "板金修復"

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        if obj is None or obj.type != 'MESH':
            layout.label(text="請先選取一個網格物件", icon='INFO')
            return

        layout.label(text=f"目標物件: {obj.name}", icon='MESH_DATA')
        col = layout.column(align=True)
        col.scale_y = 1.4
        col.operator("mesh.auto_panel_beat", icon='MOD_SMOOTH')


classes = (
    MESH_OT_auto_panel_beat,
    VIEW3D_PT_auto_panel_beater,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
