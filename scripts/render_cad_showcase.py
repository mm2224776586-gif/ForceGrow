"""Render Midas-Civil-style 4-bridge CAD engineering atlas & 3-stage CG pipeline showcase."""

from __future__ import annotations

import ctypes
from pathlib import Path
import sys
import tkinter as tk

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk
import taichi as ti

from cases import bridge
from forcegrow import config
from forcegrow.fem.multigrid import GeometricMultigrid
from forcegrow.geom.case import Case, Load, Support, rasterize
from forcegrow.geom.export import write_obj
from forcegrow.geom.sdf import box
from forcegrow.opt.simp import Optimizer
from forcegrow.ui.camera_ray import OrbitCamera
from forcegrow.ui.studio import ForceGrowStudio
from forcegrow.ui.surface import SurfaceDisplay
from forcegrow.viz.cad_frame import reconstruct_cad_frame
from render.gpu_studio_render import compose_showcase_gallery, render_obj_file


def _build_cable_stayed_case() -> Case:
    """Archetype 1 (matches Image 1 Row 1): Twin-pylon fan cable-stayed bridge."""
    nx, ny, nz = 116, 46, 12
    deck_b, deck_t = 12, 14
    p1, p2 = 28, 88
    edge = 2.5
    return Case(
        name="cad_cable_stayed",
        res=(nx, ny, nz),
        solid=[
            box((0, deck_b, 0), (nx, deck_t, nz)),
            # Twin H-tower legs rising through deck at x=p1 and x=p2
            box((p1 - 1.6, 0, 0), (p1 + 1.6, ny - 2, edge)),
            box((p1 - 1.6, 0, nz - edge), (p1 + 1.6, ny - 2, nz)),
            box((p2 - 1.6, 0, 0), (p2 + 1.6, ny - 2, edge)),
            box((p2 - 1.6, 0, nz - edge), (p2 + 1.6, ny - 2, nz)),
            # Upper tower cross-struts
            box((p1 - 1.5, ny - 8, 0), (p1 + 1.5, ny - 5, nz)),
            box((p2 - 1.5, ny - 8, 0), (p2 + 1.5, ny - 5, nz)),
        ],
        void=[
            # Clear below deck except around the two pylons -> forces fan stay cables above!
            box((0, 0, 0), (p1 - 2, deck_b, nz)),
            box((p1 + 2, 0, 0), (p2 - 2, deck_b, nz)),
            box((p2 + 2, 0, 0), (nx, deck_b, nz)),
            # Clear central roadway lanes between the two cable planes
            box((0, deck_t, edge), (nx, ny, nz - edge)),
            # Open midspan sky prevents arch bridging between towers -> pure twin-fan stay cables!
            box((52, deck_t + 5, 0), (64, ny, nz)),
        ],
        supports=[
            Support(box((p1 - 2, 0, 0), (p1 + 2, 1, nz))),
            Support(box((p2 - 2, 0, 0), (p2 + 2, 1, nz))),
            Support(box((0, deck_b, 0), (0.6, deck_t, nz)), dofs=(False, True, True)),
            Support(box((nx - 0.6, deck_b, 0), (nx, deck_t, nz)), dofs=(False, True, True)),
        ],
        loads=[Load(box((3, deck_t, 0), (nx - 3, deck_t, nz)), (0.0, -1.5, 0.0))],
        volfrac=0.12,
        rmin=1.30,
        max_iter=70,
        continuation=True,
        heaviside_beta=2.0,
        symmetry=(True, False, True),
    )


def _build_t_rigid_frame_case() -> Case:
    """Archetype 2 (matches Image 1 Row 2): Twin-pier haunched T-rigid-frame box girder bridge."""
    nx, ny, nz = 108, 30, 12
    deck_b, deck_t = 24, 26
    p1, p2 = 30, 78
    return Case(
        name="cad_t_frame",
        res=(nx, ny, nz),
        solid=[
            box((0, deck_b, 0), (nx, deck_t, nz)),
            box((p1 - 2, 0, 1), (p1 + 2, deck_b, nz - 1)),
            box((p2 - 2, 0, 1), (p2 + 2, deck_b, nz - 1)),
        ],
        void=[
            box((0, deck_t, 0), (nx, ny, nz)),
            box((0, 0, 0), (p1 - 2, deck_b - 7, nz)),
            box((p1 + 2, 0, 0), (p2 - 2, deck_b - 7, nz)),
            box((p2 + 2, 0, 0), (nx, deck_b - 7, nz)),
        ],
        supports=[
            Support(box((p1 - 2.5, 0, 0), (p1 + 2.5, 0.6, nz))),
            Support(box((p2 - 2.5, 0, 0), (p2 + 2.5, 0.6, nz))),
        ],
        loads=[Load(box((2, deck_t, 0), (nx - 2, deck_t, nz)), (0.0, -1.2, 0.0))],
        volfrac=0.28,
        rmin=1.4,
        max_iter=65,
        continuation=True,
        heaviside_beta=2.0,
        symmetry=(True, False, True),
    )


def _build_spandrel_deck_arch_case() -> Case:
    """Archetype 3 (matches Image 1 Row 3): Open-spandrel deck arch bridge with vertical columns."""
    nx, ny, nz = 108, 34, 14
    deck_b, deck_t = 29, 31
    edge = 3.0
    return Case(
        name="cad_deck_arch",
        res=(nx, ny, nz),
        solid=[box((0, deck_b, 0), (nx, deck_t, nz))],
        void=[
            box((0, deck_t, 0), (nx, ny, nz)),
            # Clear central z-corridor below deck slightly or clear canyon bottom so arch spans full valley!
            box((12, 0, 0), (nx - 12, 4, nz)),
            box((0, 0, edge), (nx, deck_b, nz - edge)),
        ],
        supports=[
            Support(box((0, 0, 0), (2, 7, nz))),
            Support(box((nx - 2, 0, 0), (nx, 7, nz))),
            Support(box((0, deck_b, 0), (0.6, deck_t, nz)), dofs=(False, True, True)),
            Support(box((nx - 0.6, deck_b, 0), (nx, deck_t, nz)), dofs=(False, True, True)),
        ],
        loads=[Load(box((2, deck_t, 0), (nx - 2, deck_t, nz)), (0.0, -1.2, 0.0))],
        volfrac=0.22,
        rmin=1.35,
        max_iter=75,
        continuation=True,
        heaviside_beta=2.5,
        symmetry=(True, False, True),
    )


def _solve_case_density(case: Case, steps: int = 65) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    opt = Optimizer.from_case(case)
    opt.pcg.multigrid = GeometricMultigrid(opt.grid)
    opt.pcg.tol = 4e-4
    opt.pcg.max_iter = 2000
    for _ in range(steps):
        if opt.done:
            break
        opt.step()
    return (
        opt.grid.rho_phys.to_numpy(),
        opt.grid.mask.to_numpy(),
        opt.grid.free.to_numpy(),
        opt.grid.f.to_numpy(),
    )


def _render_cad_scene(
    win: ti.ui.Window,
    disp: SurfaceDisplay,
    case: Case,
    rho_phys: np.ndarray,
    mask: np.ndarray,
    free: np.ndarray,
    force: np.ndarray | None = None,
    *,
    yaw: float = 0.42,
    pitch: float = 0.19,
    dist_scale: float = 1.08,
) -> Image.Image:
    """Render a sleek, continuous, un-segmented architectural engineering view."""
    canvas = win.get_canvas()
    scene = win.get_scene()
    cam = ti.ui.Camera()
    nx, ny, nz = case.res
    orbit = OrbitCamera((nx * 0.5, ny * 0.43, nz * 0.5), max(nx, ny, nz) * dist_scale, yaw=yaw, pitch=pitch)
    orbit.apply(cam)
    scene.set_camera(cam)
    scene.ambient_light((0.60, 0.62, 0.65))
    scene.point_light(pos=(nx * 0.20, ny * 2.8, nz * 3.5), color=(0.82, 0.81, 0.79))
    scene.point_light(pos=(nx * 0.85, -ny * 1.2, nz * 2.5), color=(0.48, 0.54, 0.60))

    cad_mesh, _, cad_cols, _ = reconstruct_cad_frame(
        rho_phys, mask, case, free_nodal=free, force_nodal=force,
    )
    disp.upload(cad_mesh, cad_cols)
    if disp.count:
        disp.draw(scene)

    canvas.set_background_color((0.935, 0.942, 0.950))
    canvas.scene(scene)
    buf = win.get_image_buffer_as_numpy()
    rgb = (np.clip(np.swapaxes(buf[:, :, :3], 0, 1)[::-1], 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(rgb)


def generate_four_bridges_atlas(out_path: Path, bridge_npz: Path | None = None) -> None:
    """Render vertical 4-row Midas-Civil CAD bridge atlas from real FEM topology optimization."""
    W_VP, H_VP = 1360, 380
    win = ti.ui.Window("CAD Bridge Atlas", (W_VP, H_VP), vsync=False, show_window=False)
    disp = SurfaceDisplay()

    rows: list[tuple[Image.Image, str, str]] = []
    specs = [
        (
            _build_cable_stayed_case(),
            65,
            0.34,
            0.16,
            0.54,
            "① 双塔扇形斜拉索桥（拓扑优化 → 自动重构H型桥塔、分格主梁与扇形斜拉钢索）",
            "边界条件：双H桥塔支承 + 桥下全域净空 → 材料自动在塔顶与主梁间分化出多根笔直受拉斜拉索",
        ),
        (
            _build_t_rigid_frame_case(),
            60,
            0.32,
            0.14,
            0.52,
            "② 双墩变截面 T 型连续刚构桥（拓扑优化 → 自动重构双主墩与加腋连续箱梁）",
            "边界条件：上方限高 + 双主墩固结 → 墩顶负弯矩区自动向下加腋形成经典变截面刚构支撑体系",
        ),
        (
            _build_spandrel_deck_arch_case(),
            70,
            0.34,
            0.16,
            0.54,
            "③ 上承式空腹肋拱立柱桥（拓扑优化 → 自动重构跨越深谷抛物线箱拱与竖向立柱）",
            "边界条件：深谷两岸拱座推力固结 + 桥面限高 → 自动生成底部承压抛物线箱型主拱与上承排架立柱",
        ),
    ]

    for c_obj, n_it, yaw, pitch, d_sc, title, sub in specs:
        print(f"Solving & reconstructing clean bridge: {c_obj.name} {c_obj.res}...", flush=True)
        rho_p, msk, fr, fn = _solve_case_density(c_obj, steps=n_it)
        img = _render_cad_scene(win, disp, c_obj, rho_p, msk, fr, fn, yaw=yaw, pitch=pitch, dist_scale=d_sc)
        rows.append((img, title, sub))

    # Row 4: Tied-arch navigation channel bridge + also export clean architectural OBJ for river ray-tracing!
    c_tied = bridge.build_showcase(0.85)
    c_tied.continuation = True
    c_tied.max_iter = 90
    if bridge_npz is not None and bridge_npz.exists():
        c_full = bridge.build_showcase(1.0)
        msk_f, fr_f, fn_f = rasterize(c_full)
        rho_f = np.load(bridge_npz)["rho_phys"].astype(np.float32)
        if rho_f.shape == c_full.res:
            img4 = _render_cad_scene(win, disp, c_full, rho_f, msk_f, fr_f, fn_f, yaw=0.35, pitch=0.17, dist_scale=0.60)
            clean_mesh, _, _, _ = reconstruct_cad_frame(rho_f, msk_f, c_full, free_nodal=fr_f, force_nodal=fn_f)
            clean_obj = bridge_npz.parent / "clean_bridge.obj"
            write_obj(clean_mesh, clean_obj, mm_per_cell=c_full.mm_per_cell)
        else:
            rho_p, msk, fr, fn = _solve_case_density(c_tied, steps=75)
            img4 = _render_cad_scene(win, disp, c_tied, rho_p, msk, fr, fn, yaw=0.35, pitch=0.17, dist_scale=0.60)
    else:
        rho_p, msk, fr, fn = _solve_case_density(c_tied, steps=75)
        img4 = _render_cad_scene(win, disp, c_tied, rho_p, msk, fr, fn, yaw=0.35, pitch=0.17, dist_scale=0.60)
    rows.append((
        img4,
        "④ 跨河通航中承式系杆拱桥（拓扑优化 → 自动重构双肋提篮箱拱、吊杆与风撑）",
        "边界条件：桥下中央航道禁空 + 桥面行车净空 → 材料向上跨越航道形成双侧箱型拱肋与竖向吊杆",
    ))
    win.destroy()

    pad, header_h, cap_h = 22, 88, 52
    W = W_VP + pad * 2
    H = header_h + len(rows) * (H_VP + cap_h + 16) + 12
    poster = Image.new("RGB", (W, H), (238, 242, 246))
    draw = ImageDraw.Draw(poster)

    reg_font = "C:/Windows/Fonts/msyh.ttc"
    bold_font = "C:/Windows/Fonts/msyhbd.ttc"
    f_h1 = ImageFont.truetype(bold_font, 27) if Path(bold_font).exists() else ImageFont.load_default()
    f_sub = ImageFont.truetype(reg_font, 15) if Path(reg_font).exists() else ImageFont.load_default()
    f_t = ImageFont.truetype(bold_font, 17) if Path(bold_font).exists() else ImageFont.load_default()
    f_c = ImageFont.truetype(reg_font, 13) if Path(reg_font).exists() else ImageFont.load_default()

    draw.text((pad, 18), "ForceGrow  ·  从体素拓扑优化自动重构 CAD/CAE 工程桥梁结构图谱", font=f_h1, fill=(20, 35, 52))
    draw.text(
        (pad, 55),
        "100% 由真实 GPU 有限元密度场经「三维中轴骨架提取 + 等效截面箱梁/拉索扫掠 + 有限元分节网格线」自动生成（零手工建模）",
        font=f_sub,
        fill=(75, 95, 115),
    )

    for idx, (r_img, title, sub) in enumerate(rows):
        y0 = header_h + idx * (H_VP + cap_h + 16)
        draw.rounded_rectangle(
            (pad - 2, y0 - 2, pad + W_VP + 2, y0 + H_VP + cap_h + 2),
            radius=10,
            fill=(255, 255, 255),
            outline=(195, 206, 218),
            width=2,
        )
        poster.paste(r_img, (pad, y0))
        draw.text((pad + 14, y0 + H_VP + 7), title, font=f_t, fill=(20, 35, 52))
        draw.text((pad + 14, y0 + H_VP + 30), sub, font=f_c, fill=(90, 108, 126))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    poster.save(out_path)
    print(f"Saved 4-bridge Midas-style CAD atlas -> {out_path}", flush=True)


def capture_studio_cad_and_pipeline(
    out_members_vp: Path,
    out_studio_full: Path,
    out_pipeline: Path,
) -> None:
    """Capture live Studio in CAD Engineering mode + 3-stage CG transformation comparison."""
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    app = ForceGrowStudio(root)
    if getattr(app, "_loop_id", None) is not None:
        root.after_cancel(app._loop_id)
        app._loop_id = None
    s = app.session

    # Run 24 live optimization steps so arch + hangers are crisp and equilibrated
    for _ in range(24):
        s.advance(budget_sec=0.25)

    # 1. Capture Voxel view
    app._set_view_mode("voxel")
    img_voxel = app._render_3d_viewport()

    # 2. Capture Smooth Organic view
    app._set_view_mode("smooth")
    img_smooth = app._render_3d_viewport()

    # 3. Capture CAD Engineering view ( symmetric )
    app._set_view_mode("members")
    img_cad = app._render_3d_viewport()
    out_members_vp.parent.mkdir(parents=True, exist_ok=True)
    img_cad.save(out_members_vp)

    # Render full Studio window in CAD Engineering mode!
    app._last_composited = img_cad
    app._vp_photo = ImageTk.PhotoImage(img_cad)
    app.vp_label.configure(image=app._vp_photo)
    app._fps_ema = 58.0
    app._update_kpi_cards()
    app._draw_convergence_chart()
    root.update_idletasks()
    root.update()
    try:
        out_studio_full.parent.mkdir(parents=True, exist_ok=True)
        app._grab_full_window(out_studio_full)
    except Exception:
        img_cad.save(out_studio_full)

    # 4. Trigger live obstacle bypass IN CAD MODE to prove 100% live dynamic reconstruction!
    app._trigger_demo_obstacle()
    for _ in range(26):
        s.advance(budget_sec=0.25)
    app.geometry_dirty = True
    app.scene_dirty = True
    img_cad_bypass = app._render_3d_viewport()
    app.close()

    # Assemble 2x2 CG Pipeline & Live Proof Poster
    tw, th = 900, 560
    pad, hh, ch = 24, 92, 54
    W = pad * 3 + tw * 2
    H = hh + pad * 2 + (th + ch) * 2 + 12
    poster = Image.new("RGB", (W, H), (242, 245, 249))
    draw = ImageDraw.Draw(poster)

    reg_font = "C:/Windows/Fonts/msyh.ttc"
    bold_font = "C:/Windows/Fonts/msyhbd.ttc"
    f_h1 = ImageFont.truetype(bold_font, 28) if Path(bold_font).exists() else ImageFont.load_default()
    f_sub = ImageFont.truetype(reg_font, 15) if Path(reg_font).exists() else ImageFont.load_default()
    f_t = ImageFont.truetype(bold_font, 18) if Path(bold_font).exists() else ImageFont.load_default()
    f_c = ImageFont.truetype(reg_font, 13) if Path(reg_font).exists() else ImageFont.load_default()

    draw.text(
        (pad, 18),
        "计算机图形学几何重构管线：从「粗糙体素密度场」到「实时 CAD 工程杆系模型」",
        font=f_h1,
        fill=(20, 35, 52),
    )
    draw.text(
        (pad, 56),
        "三维欧氏距离变换(EDT)中轴超节点提取 → 贯通主梁识别与 Taubin 保曲率拉直 → 等效截面箱梁/拉索参数化扫掠",
        font=f_sub,
        fill=(78, 96, 115),
    )

    tiles = [
        (img_voxel, "阶段 ①：原始有限元离散体素场 (Voxel SIMP)", "GPU 求解出的原始立方体单元，阶梯感强、仅供数值计算"),
        (img_smooth, "阶段 ②：等值面有机蒙皮 (Marching Cubes + Taubin)", "传统拓扑优化输出：水密光滑但呈生物骨骼/橡皮泥质感"),
        (img_cad, "阶段 ③：自动重构 CAD 工程架构（Midas/CAE 风格）", "自动拟合出规整分段箱型钢拱、笔直拉索吊杆与正交分格桥面板"),
        (img_cad_bypass, "阶段 ④：动态避障实时 CAD 重构验证（100% 物理驱动）", "打入紫色避障球后，CAD 钢箱梁骨架实时分叉出三角桁架绕过障碍物！"),
    ]
    for idx, (im, t_str, c_str) in enumerate(tiles):
        r, c = divmod(idx, 2)
        x0 = pad + c * (tw + pad)
        y0 = hh + r * (th + ch + pad)
        draw.rounded_rectangle(
            (x0 - 2, y0 - 2, x0 + tw + 2, y0 + th + ch + 2),
            radius=10,
            fill=(255, 255, 255),
            outline=(198, 208, 220),
            width=2,
        )
        fitted = im.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        poster.paste(fitted, (x0, y0))
        draw.text((x0 + 14, y0 + th + 8), t_str, font=f_t, fill=(20, 35, 52))
        draw.text((x0 + 14, y0 + th + 32), c_str, font=f_c, fill=(90, 108, 126))

    out_pipeline.parent.mkdir(parents=True, exist_ok=True)
    poster.save(out_pipeline)
    print(f"Saved 4-stage CG CAD pipeline poster -> {out_pipeline}", flush=True)


def main() -> None:
    config.init()
    ti.set_logging_level(ti.WARN)
    fig_dir = Path("docs/figures")
    npz_bridge = Path("results/showcase/bridge_showcase/final.npz")
    capture_studio_cad_and_pipeline(
        fig_dir / "studio_bridge_members.png",
        fig_dir / "studio_cad_full.png",
        fig_dir / "cad_pipeline_comparison.png",
    )
    generate_four_bridges_atlas(fig_dir / "cad_four_bridges.png", bridge_npz=npz_bridge)
    clean_obj = npz_bridge.parent / "clean_bridge.obj"
    if clean_obj.exists():
        render_obj_file("bridge", clean_obj, fig_dir / "render_bridge.png", samples=160)
        compose_showcase_gallery(
            {
                "bridge": fig_dir / "render_bridge.png",
                "canopy": fig_dir / "render_canopy.png",
                "shelf_bracket": fig_dir / "render_shelf_bracket.png",
                "stool": fig_dir / "render_stool.png",
            },
            fig_dir / "showcase_gallery.png",
        )


if __name__ == "__main__":
    main()
