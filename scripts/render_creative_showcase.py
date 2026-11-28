"""Capture live interactive obstacle-bypassing in ForceGrowStudio and assemble creative poster."""

import ctypes
from pathlib import Path
from time import perf_counter
import sys
import tkinter as tk

from PIL import Image, ImageDraw, ImageFont, ImageTk
import taichi as ti

from forcegrow import config
from forcegrow.ui.studio import ForceGrowStudio


def capture_live_obstacle_bypass(out_ui_path: Path, out_vp_path: Path) -> None:
    """Grow interactive bridge, punch purple obstacle spheres into main arch, and capture bypass."""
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

    def advance_to(step: int) -> None:
        while len(s.optimizer.history) < step:
            s.advance(budget_sec=0.25)
            if s.paused or not s.brush.stable:
                raise RuntimeError(s.solve_error or 'Studio cannot advance the current structure.')

    # Capture paired event history at completed OC steps.
    advance_to(28)

    # 2. Trigger one-click obstacle punch right through the main load-bearing arch limbs!
    app._trigger_demo_obstacle()

    # 3. Advance 34 warm-start steps so the severed arch bifurcates organically around the spheres!
    advance_to(62)

    app.geometry_dirty = True
    app.scene_dirty = True
    vp_img = app._render_3d_viewport()
    out_vp_path.parent.mkdir(parents=True, exist_ok=True)
    vp_img.save(out_vp_path)

    app._last_composited = vp_img
    app._vp_photo = ImageTk.PhotoImage(vp_img)
    app.vp_label.configure(image=app._vp_photo)
    # Measure the redraw through the same camera and image path used by the studio.
    start = perf_counter()
    for _ in range(3):
        app._render_3d_viewport()
    app._fps_ema = 3 / (perf_counter() - start)
    app._update_kpi_cards()
    app._draw_convergence_chart()
    root.update_idletasks()
    root.update()

    try:
        out_ui_path.parent.mkdir(parents=True, exist_ok=True)
        app._grab_full_window(out_ui_path)
        print("Obstacle:", app.kpi_comp[1].cget("text"), flush=True)
        app._set_view_mode("principal")
        app._render_3d_viewport()
        if app.vein_future is None:
            raise RuntimeError("No equilibrated solution for the principal stress view.")
        app.vein_future.result(timeout=45)
        image = app._render_3d_viewport()
        counts = [view.count // 3 for view in app.vein_displays]
        if min(counts) == 0:
            raise RuntimeError(f"Empty principal stress mesh: {counts}")
        image.save(out_ui_path.with_name("studio_principal_stress.png"))
        print("Studio PSL triangles (compression, tension):", counts, flush=True)
        s.quick_load_preset("right")
        advance_to(64)
        app._update_kpi_cards()
        print("Offset load:", app.kpi_comp[1].cget("text"), flush=True)
    finally:
        app.close()


def build_creative_poster(
    veins_path: Path,
    tower_path: Path,
    bypass_vp_path: Path,
    bypass_ui_path: Path,
    out_path: Path,
) -> None:
    """Assemble high-impact 2x2 Creative Showstoppers presentation poster."""
    tile_w, tile_h = 920, 575
    pad, header_h, cap_h = 26, 96, 58
    W = pad * 3 + tile_w * 2
    H = header_h + pad * 2 + (tile_h + cap_h) * 2 + 14
    poster = Image.new("RGB", (W, H), (244, 242, 236))
    draw = ImageDraw.Draw(poster)

    reg_font = "C:/Windows/Fonts/msyh.ttc"
    bold_font = "C:/Windows/Fonts/msyhbd.ttc"
    f_h1 = ImageFont.truetype(bold_font, 30) if Path(reg_font).exists() else ImageFont.load_default()
    f_sub = ImageFont.truetype(reg_font, 16) if Path(reg_font).exists() else ImageFont.load_default()
    f_t = ImageFont.truetype(bold_font, 19) if Path(reg_font).exists() else ImageFont.load_default()
    f_c = ImageFont.truetype(reg_font, 14) if Path(reg_font).exists() else ImageFont.load_default()

    draw.text(
        (pad, 20),
        "ForceGrow  ·  拱桥与双曲塔的拓扑优化",
        font=f_h1,
        fill=(21, 34, 50),
    )
    draw.text(
        (pad, 60),
        "CUDA 无矩阵有限元　·　平衡态主应力轨迹　·　双曲壳斜交网筒　·　交互载荷与几何约束",
        font=f_sub,
        fill=(82, 100, 118),
    )

    panels = [
        (
            veins_path,
            "① X-Ray 冰晶半透明桥壳 · 三维拉压主应力脉络",
            "宝蓝为主压应力，赤金为主拉应力；两类管径共用幅值标尺，显示未变形构形",
        ),
        (
            tower_path,
            "② 双螺旋受扭仿生晶格摩天塔（±45° 斜交外骨骼）",
            "顶环 8 点切向与轴向载荷，保留双向最小肋芯，在允许的壳层内优化杆件截面",
        ),
        (
            bypass_vp_path,
            "③ 拱桥动态避障 · 编辑后的结构与净空",
            "紫色球表示新增禁区；设计单元避开障碍，柔度卡显示编辑前后平衡解的差异",
        ),
        (
            bypass_ui_path,
            "④ 全中文交互演示工作台 · 实时避障与事件追踪",
            "新增「🟣 放避障」与「🎯 一键主拱穿洞避障演示」，收敛曲线自动标注打洞与愈合全过程",
        ),
    ]

    for idx, (img_path, title, caption) in enumerate(panels):
        if not img_path.exists():
            continue
        r, c = divmod(idx, 2)
        x0 = pad + c * (tile_w + pad)
        y0 = header_h + r * (tile_h + cap_h + pad)
        draw.rounded_rectangle(
            (x0 - 2, y0 - 2, x0 + tile_w + 2, y0 + tile_h + cap_h + 2),
            radius=12,
            fill=(255, 255, 255),
            outline=(206, 214, 224),
            width=2,
        )
        src = Image.open(img_path).convert("RGB")
        src_ratio = src.width / src.height
        dst_ratio = tile_w / tile_h
        if abs(src_ratio - dst_ratio) < 0.08:
            fitted = src.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        else:
            fitted = Image.new("RGB", (tile_w, tile_h), (242, 245, 249))
            scale = min(tile_w / src.width, tile_h / src.height)
            nw, nh = round(src.width * scale), round(src.height * scale)
            resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
            fitted.paste(resized, ((tile_w - nw) // 2, (tile_h - nh) // 2))
        poster.paste(fitted, (x0, y0))
        draw.text((x0 + 16, y0 + tile_h + 10), title, font=f_t, fill=(21, 34, 50))
        draw.text((x0 + 16, y0 + tile_h + 35), caption, font=f_c, fill=(95, 112, 130))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    poster.save(out_path)
    print(f"Saved 2x2 creative showstoppers poster -> {out_path}", flush=True)


def main() -> None:
    config.init()
    ti.set_logging_level(ti.WARN)
    vp_out = Path("docs/figures/render_obstacle_bypass.png")
    ui_out = Path("docs/figures/studio_obstacle_live.png")
    capture_live_obstacle_bypass(ui_out, vp_out)
    build_creative_poster(
        Path("docs/figures/render_stress_veins.png"),
        Path("docs/figures/render_torsion_tower.png"),
        vp_out,
        ui_out,
        Path("docs/figures/creative_showstoppers.png"),
    )


if __name__ == "__main__":
    main()
