"""滤镜提取器 — 从基准图反推相机照片风格文件（PF2 / PF3），并支持滤镜试拍预览。"""
from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageDraw, ImageTk

import numpy as np
import engine as E
import replica as R
from metrics import replica_percent
from pathlib import Path

# ---------- 设计系统 ----------
FONT = "Helvetica Neue"
BG = "#FFFFFF"          # 窗口底色（功能区无底色）
CARD = "#F7F9FC"        # 仅「使用方法 / 输出设置」卡片底色
BORDER = "#DFE5EE"      # 卡片描边
TEXT = "#1C2430"        # 主文字
SUBTEXT = "#6B7688"     # 次要文字
ACCENT = "#2D6CDF"      # 主强调色
ACCENT_HOVER = "#2058BF"
PREVIEW_BG = "#F4F6F9"  # 预览画布底色
GUTTER = 12             # 卡片/预览框之间的统一间距，保证左右边缘对齐


def setup_style(root: tk.Tk):
    st = ttk.Style(root)
    st.theme_use("clam")
    st.configure(".", background=BG, foreground=TEXT, font=(FONT, 11))
    st.configure("TFrame", background=BG)
    st.configure("TLabel", background=BG, foreground=TEXT, font=(FONT, 11))
    st.configure("TEntry", fieldbackground="#FFFFFF", bordercolor=BORDER,
                 padding=6, relief="flat", font=(FONT, 11))
    st.map("TEntry", bordercolor=[("focus", ACCENT)])
    st.configure("TButton", background="#FFFFFF", foreground=TEXT, bordercolor=BORDER,
                 padding=(11, 7), relief="flat", font=(FONT, 11))
    st.map("TButton", background=[("active", "#F0F3F9"), ("pressed", "#E3E9F3")],
           bordercolor=[("active", "#C8D2E2")])
    st.configure("Accent.TButton", background=ACCENT, foreground="#FFFFFF",
                 bordercolor=ACCENT, padding=(14, 11), relief="flat", font=(FONT, 12, "bold"))
    st.map("Accent.TButton", background=[("active", ACCENT_HOVER), ("pressed", "#194AA0")],
           bordercolor=[("active", ACCENT_HOVER)])
    st.configure("TabOn.TButton", background=ACCENT, foreground="#FFFFFF",
                 bordercolor=ACCENT, borderwidth=0, padding=(0, 11),
                 relief="flat", font=(FONT, 12, "bold"))
    st.map("TabOn.TButton", background=[("active", ACCENT_HOVER)],
           bordercolor=[("active", ACCENT_HOVER)])
    st.configure("TabOff.TButton", background=BG, foreground=SUBTEXT,
                 bordercolor=BG, borderwidth=0, padding=(0, 11),
                 relief="flat", font=(FONT, 12, "bold"))
    st.map("TabOff.TButton", background=[("active", "#F0F3F9")],
           foreground=[("active", TEXT)])
    # 滚动条显式配色，避免跟随系统暗色模式变色
    st.configure("Vertical.TScrollbar", background="#C9D2E0", troughcolor="#F1F4F9",
                 bordercolor="#F1F4F9", arrowcolor="#6B7688", darkcolor="#C9D2E0",
                 lightcolor="#C9D2E0", relief="flat", arrowsize=11)
    st.map("Vertical.TScrollbar", background=[("active", "#AFBBD0"), ("pressed", "#9FAEC6")])


# ---------- 圆角按钮 ----------
class RoundedButton(tk.Canvas):
    """带小圆角的扁平按钮，Canvas 自绘，各平台外观一致。

    kind: "primary"（蓝底白字）/ "tab"（顶部选项卡，用 set_selected 切换）
    """

    def __init__(self, parent, text, command=None, kind="primary", bg=None,
                 radius=8, height=38, width=None, font=None):
        self._parent_bg = bg or parent.cget("bg")
        self._text = text
        self._command = command
        self._kind = kind
        self._radius = radius
        self._height = height
        self._btn_font = font or tkfont.Font(family=FONT, size=12, weight="bold")
        self._enabled = True
        self._hover = False
        self._pressed = False
        self._selected = (kind == "tab_on")
        pad = 14 if kind in ("tab", "tab_on", "tab_off") else 18
        self._reqw = width if width is not None else self._btn_font.measure(text) + pad * 2
        self._btn_w = self._reqw
        super().__init__(parent, width=self._reqw, height=height, bg=self._parent_bg,
                         highlightthickness=0, bd=0, takefocus=1, cursor="hand2")
        self.bind("<Configure>", self._on_configure)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<space>", lambda e: self._fire())
        self._draw()

    # -- 配色 --
    def _colors(self):
        if self._kind in ("tab", "tab_on", "tab_off"):
            if self._kind == "tab_on" or self._selected:
                return ACCENT, ACCENT_HOVER, "#194AA0", "#FFFFFF", None
            return BG, "#F0F3F9", "#E3E9F3", SUBTEXT, None
        return ACCENT, ACCENT_HOVER, "#194AA0", "#FFFFFF", None

    # 超采样生成圆角背景（PIL 绘制后 LANCZOS 缩小），边缘平滑，不会出现切角/锯齿
    _PIL_CACHE = {}

    @classmethod
    def _rounded_pil(cls, w, h, r, fill, bg):
        key = (w, h, r, fill, bg)
        im = cls._PIL_CACHE.get(key)
        if im is not None:
            return im
        ss = 4
        big = Image.new("RGB", (w * ss, h * ss), bg)
        ImageDraw.Draw(big).rounded_rectangle(
            [0, 0, w * ss - 1, h * ss - 1], radius=r * ss, fill=fill)
        im = big.resize((w, h), Image.LANCZOS)
        cls._PIL_CACHE[key] = im
        return im

    def _draw(self):
        self.delete("all")
        w = max(int(self._btn_w), self._height)
        h = self._height
        fill, hover, press, fg, border = self._colors()
        if not self._enabled:
            fill_c, text_c = "#B7C9EC", "#F4F7FD"
        else:
            fill_c = press if self._pressed else (hover if self._hover else fill)
            text_c = fg
        im = self._rounded_pil(w, h, min(self._radius, h // 2), fill_c, self._parent_bg)
        self._bg_img = ImageTk.PhotoImage(im)
        self.create_image(0, 0, anchor="nw", image=self._bg_img)
        self.create_text(w / 2.0, h / 2.0, text=self._text, fill=text_c, font=self._btn_font)

    # -- 事件 --
    def _on_configure(self, e):
        if e.width > 1 and e.width != self._btn_w:
            self._btn_w = e.width
            self._draw()

    def _on_enter(self, e):
        self._hover = True
        self._draw()

    def _on_leave(self, e):
        self._hover = False
        self._pressed = False
        self._draw()

    def _on_press(self, e):
        if not self._enabled:
            return
        self._pressed = True
        self._draw()

    def _on_release(self, e):
        if not self._enabled or not self._pressed:
            self._pressed = False
            return
        self._pressed = False
        self._draw()
        inside = 0 <= e.x <= self.winfo_width() and 0 <= e.y <= self.winfo_height()
        if inside:
            self._fire()

    def _fire(self):
        if self._enabled and self._command:
            self._command()

    # -- 兼容 ttk 的 config(state=...) --
    def configure(self, **kw):
        redraw = False
        if "state" in kw:
            st = str(kw.pop("state"))
            self._enabled = st != "disabled"
            super().configure(cursor="hand2" if self._enabled else "")
            redraw = True
        if "text" in kw:
            self._text = kw.pop("text")
            redraw = True
        res = super().configure(**kw) if kw else None
        if redraw:
            self._draw()
        return res

    config = configure

    def set_selected(self, flag):
        self._selected = bool(flag)
        self._draw()


# ---------- 全局滚轮分发（修复 macOS 触控板双指滚动） ----------
def _find_scroll_owner(widget):
    """沿 master 链找到控件所属的 ScrollArea。"""
    w = widget
    while w is not None:
        owner = getattr(w, "_scroll_owner", None)
        if owner is not None:
            return owner
        w = getattr(w, "master", None)
    return None


def _scroll_px(owner, px):
    """按像素精确滚动。ScrollArea 的 canvas 已设 yscrollincrement=1，1 unit = 1px。"""
    if not px:
        return
    canvas = owner.canvas
    # 滚动范围内夹紧，避免边界处空转重绘
    top, bottom = canvas.yview()
    if bottom - top >= 0.999:
        return
    canvas.yview_scroll(int(px), "units")


def wheel_dispatch(event):
    """统一处理 <MouseWheel>（传统鼠标滚轮）。"""
    owner = _find_scroll_owner(event.widget)
    if owner is None:
        return None
    d = event.delta
    if d:
        # macOS 鼠标滚轮 delta 约 ±1/行，Windows 约 ±120/格
        lines = d if abs(d) < 20 else d / 120.0
        _scroll_px(owner, -lines * 42)
    return "break"


def touchpad_dispatch(event):
    """处理 macOS Tk 9 的 <TouchpadScroll>：解包 dx<<16|dy，逐像素直接滚动（不量化、不累积）。"""
    owner = _find_scroll_owner(event.widget)
    if owner is None:
        return None
    raw = int(event.delta)
    low = raw & 0xFFFF
    dy = low if low < 0x8000 else low - 0x10000  # 低 16 位有符号像素增量
    if dy:
        _scroll_px(owner, -dy)
    return "break"


def button_scroll(event, direction):
    """Linux / X11 的 <Button-4>/<Button-5> 滚轮。"""
    owner = _find_scroll_owner(event.widget)
    if owner is None:
        return None
    _scroll_px(owner, direction * 48)
    return "break"


class BoxPreview:
    """并排方框预览：每格宽度填满所在列、高度按图片比例自适应；点击图片用系统看图工具打开大图。"""

    def __init__(self, parent, root, labels, max_cols=3, top_pad=0):
        self.root = root
        self.max_cols = max_cols
        self.labels = []
        self.sources = []
        self._tkimgs = []
        self._sizes = []      # 每格已渲染的 (宽, 高)，(0, 占位高) 表示空占位
        self.canvases = []
        self._pending = set()
        self.row = None
        self._tmpdir = None

        self.host = tk.Frame(parent, bg=BG)
        self.host.pack(fill="x", pady=(top_pad, 0))

        self._build_boxes(labels)

    PLACEHOLDER_H = 150

    def _build_boxes(self, labels):
        """按 labels 重建方框行。"""
        if self.row is not None:
            self.row.destroy()
        self.labels = list(labels)
        self.sources = [None] * len(labels)
        self._tkimgs = [None] * len(labels)
        self._sizes = [(0, self.PLACEHOLDER_H)] * len(labels)
        self._pending = set()
        self.canvases = []

        row = tk.Frame(self.host, bg=BG)
        row.pack(fill="x")
        self.row = row
        cols = min(self.max_cols, len(labels)) if labels else 1
        for i, lab in enumerate(labels):
            r, c = divmod(i, cols)
            box = tk.Frame(row, bg=BORDER, bd=0)
            # 外侧不留边、相邻框之间统一 GUTTER，保证与上方卡片左右边缘对齐
            if c == 0:
                px = (0, GUTTER // 2)
            elif c == cols - 1:
                px = (GUTTER // 2, 0)
            else:
                px = (GUTTER // 2, GUTTER // 2)
            # sticky="new"：同排各卡片顶部对齐，各自高度随图片比例，不互相拉伸
            box.grid(row=r, column=c, sticky="new", padx=px, pady=(0, GUTTER))
            row.grid_columnconfigure(c, weight=1, uniform="preview_col")
            inner = tk.Frame(box, bg=CARD, bd=0)
            inner.pack(fill="both", expand=True, padx=1, pady=1)
            tk.Label(inner, text=lab, bg=CARD, fg=TEXT, font=(FONT, 11, "bold"),
                     wraplength=280, justify="left").pack(anchor="w", padx=10, pady=(7, 6))
            cv = tk.Canvas(inner, bg=PREVIEW_BG, height=self.PLACEHOLDER_H,
                           highlightthickness=0, bd=0, cursor="hand2")
            cv.pack(fill="both", expand=True, padx=8, pady=(0, 8))
            cv._last_w = None
            # widget 级绑定优先于 Canvas 类绑定，避免 macOS 上被 delta/120 吞掉
            cv.bind("<MouseWheel>", wheel_dispatch, add="+")
            cv.bind("<TouchpadScroll>", touchpad_dispatch, add="+")
            cv.bind("<Button-4>", lambda e: button_scroll(e, -1), add="+")
            cv.bind("<Button-5>", lambda e: button_scroll(e, 1), add="+")
            cv.bind("<Configure>", lambda e, idx=i: self._on_canvas_configure(e, idx))
            cv.bind("<Button-1>", lambda e, idx=i: self._open_in_viewer(idx))
            self.canvases.append(cv)

    def _on_canvas_configure(self, event, idx):
        """只在方框宽度真的变化时重排；滚动造成的位置变化、改高度触发的 Configure 都忽略。"""
        cv = event.widget
        if cv._last_w == event.width:
            return
        cv._last_w = event.width
        self._pending.add(idx)
        self.root.after_idle(self._flush)

    def _flush(self):
        pending = sorted(self._pending)
        self._pending.clear()
        for idx in pending:
            self._render_tile(idx)

    def _render_tile(self, idx):
        if idx >= len(self.canvases) or idx >= len(self.sources):
            return
        cv = self.canvases[idx]
        src = self.sources[idx]
        if src is None:
            if self._sizes[idx] != (0, self.PLACEHOLDER_H):
                self._sizes[idx] = (0, self.PLACEHOLDER_H)
                self._tkimgs[idx] = None
                cv.configure(height=self.PLACEHOLDER_H)
                cv.delete("all")
            return
        w = cv.winfo_width()
        if w <= 1:
            return
        sw, sh = src.size
        h = max(1, int(round(w * sh / sw)))
        if self._sizes[idx] == (w, h) and self._tkimgs[idx] is not None:
            return
        cv.configure(height=h)
        img = src.resize((w, h), Image.LANCZOS)
        ph = ImageTk.PhotoImage(img)
        self._tkimgs[idx] = ph
        self._sizes[idx] = (w, h)
        cv.delete("all")
        cv.create_image(0, 0, anchor="nw", image=ph)

    def _open_in_viewer(self, idx):
        """点击图片：把当前图写到临时文件，交给系统默认图片查看器打开。"""
        if idx >= len(self.sources) or self.sources[idx] is None:
            return
        try:
            if self._tmpdir is None:
                self._tmpdir = tempfile.mkdtemp(prefix="FilterExtractor_")
            safe = re.sub(r"[^\w.\-]+", "_", self.labels[idx]).strip("_") or "image"
            path = os.path.join(self._tmpdir, "%02d_%s.png" % (idx + 1, safe))
            self.sources[idx].save(path, "PNG")
            if sys.platform == "darwin":
                subprocess.Popen(["open", path])
            elif os.name == "nt":
                os.startfile(path)  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception as e:
            messagebox.showerror("无法打开图片", str(e))

    def reset(self, labels):
        self._build_boxes(labels)

    def show(self, pil_images):
        self.sources = list(pil_images)
        for i in range(len(self.canvases)):
            self._sizes[i] = None
            self._tkimgs[i] = None
        self._pending = set(range(len(self.canvases)))
        self._flush()


class ScrollArea(tk.Frame):
    """竖直到底可滚动的容器，滚轮分发到当前光标所在的页面。"""
    def __init__(self, parent, root, **kw):
        super().__init__(parent, bg=BG, **kw)
        self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0, bd=0,
                                yscrollincrement=1)  # 1 unit = 1px，才能像素级平滑滚动
        self.canvas._scroll_owner = self
        self.vs = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vs.set)
        self.vs.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = tk.Frame(self.canvas, bg=BG, padx=22, pady=16)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self._last_bbox = None
        self._last_inner_size = None

        def _sync_scrollregion(e=None):
            # 滚动时 inner 只是"位置"变化也会发 Configure，尺寸没变就不必重算 bbox
            if e is not None:
                size = (e.width, e.height)
                if size == self._last_inner_size:
                    return
                self._last_inner_size = size
            bbox = self.canvas.bbox("all")
            if bbox != self._last_bbox:
                self._last_bbox = bbox
                self.canvas.configure(scrollregion=bbox)
        self._sync_scrollregion = _sync_scrollregion
        self.inner.bind("<Configure>", _sync_scrollregion)
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfig(self._win, width=e.width))
        # widget 级绑定优先于 Canvas 类绑定，阻止 macOS 内建 delta/120 吞掉触控板滚动
        self.canvas.bind("<MouseWheel>", wheel_dispatch, add="+")
        self.canvas.bind("<TouchpadScroll>", touchpad_dispatch, add="+")
        self.canvas.bind("<Button-4>", lambda e: button_scroll(e, -1), add="+")
        self.canvas.bind("<Button-5>", lambda e: button_scroll(e, 1), add="+")


def _to_pil(arr):
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("滤镜提取器")
        self.root.geometry("1040x800")
        self.root.minsize(880, 600)
        # 固定为浅色外观 + 显式底色：不跟随系统暗色模式变色
        self.root.configure(bg=BG)
        try:
            self.root.tk.call("tk::unsupported::MacWindowStyle", "appearance",
                              self.root._w, "aqua")
        except tk.TclError:
            pass
        setup_style(root)

        # 全局滚轮只注册一次，靠 _find_scroll_owner 定位当前页面
        root.bind_all("<MouseWheel>", wheel_dispatch, add="+")
        root.bind_all("<TouchpadScroll>", touchpad_dispatch, add="+")
        root.bind_all("<Button-4>", lambda e: button_scroll(e, -1), add="+")
        root.bind_all("<Button-5>", lambda e: button_scroll(e, 1), add="+")

        self._init_vars()

        # 顶部导航：两个按钮各占一半，铺满整行
        nav = tk.Frame(root, bg=BG)
        nav.pack(fill="x", padx=8, pady=(8, 2))
        self.nav_btns = []
        for i, text in enumerate(["滤镜提取", "滤镜测试"]):
            b = RoundedButton(nav, text=text, kind="tab",
                              command=lambda idx=i: self._select_tab(idx), bg=BG)
            b.grid(row=0, column=i, sticky="ew", padx=4)
            nav.grid_columnconfigure(i, weight=1, uniform="nav_col")
            self.nav_btns.append(b)

        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True)
        self.pages = []
        for _ in range(2):
            p = tk.Frame(body, bg=BG)
            self.pages.append(p)

        s1 = ScrollArea(self.pages[0], root)
        s1.pack(fill="both", expand=True)
        self._build_top_cards(s1.inner)
        self._build_preview(s1.inner)

        s2 = ScrollArea(self.pages[1], root)
        s2.pack(fill="both", expand=True)
        self._build_test(s2.inner)

        self._select_tab(0)

    def _select_tab(self, idx):
        for i, b in enumerate(self.nav_btns):
            b.set_selected(i == idx)
        for i, p in enumerate(self.pages):
            if i == idx:
                p.pack(fill="both", expand=True)
            else:
                p.pack_forget()

    def _init_vars(self):
        self.cal_graded = tk.StringVar()
        self.cal_out = tk.StringVar(value=os.path.expanduser("~/Desktop"))
        self.cal_title = tk.StringVar(value="My Style")
        self.cal_pf2 = tk.BooleanVar(value=True)
        self.cal_pf3 = tk.BooleanVar(value=True)
        self.cal_busy = False
        self.cal_chart_dir = os.path.expanduser("~/Desktop")  # 基准图上次保存目录（首次默认桌面）
        self.cal_graded_img = None  # 导入的调色后图
        self.cal_pf2_img = None     # PF2 复刻效果
        self.cal_pf3_img = None     # PF3 复刻效果
        self.test_img = tk.StringVar()
        self.test_pfs = []
        self.test_busy = False
        self.test_orig_img = None   # 滤镜测试：已选原图（立即展示）

    # ---------- 通用组件 ----------
    def _card(self, parent, padx=16, pady=14):
        """带细描边的浅色卡片。"""
        wrap = tk.Frame(parent, bg=BORDER, bd=0)
        body = tk.Frame(wrap, bg=CARD, bd=0)
        body.pack(fill="both", expand=True, padx=1, pady=1)
        content = tk.Frame(body, bg=CARD, bd=0)
        content.pack(fill="both", expand=True, padx=padx, pady=pady)
        return wrap, content

    def _card_title(self, parent, text):
        tk.Label(parent, text=text, bg=CARD, fg=TEXT,
                 font=(FONT, 12, "bold")).pack(anchor="w", pady=(0, 12))

    def _entry(self, parent, var, width=18, bg=CARD):
        """四边闭合的输入框：外层 1px 描边 Frame + 内层无边框 Entry，聚焦时描边变蓝。"""
        wrap = tk.Frame(parent, bg=BORDER, bd=0)
        entry = tk.Entry(wrap, textvariable=var, width=width, relief="flat", bd=0,
                         highlightthickness=0, bg="#FFFFFF", fg=TEXT,
                         insertbackground=TEXT, font=(FONT, 11))
        entry.pack(fill="both", expand=True, padx=1, pady=1, ipady=4)
        entry.bind("<FocusIn>", lambda e: wrap.configure(bg=ACCENT))
        entry.bind("<FocusOut>", lambda e: wrap.configure(bg=BORDER))
        return wrap

    @staticmethod
    def _short_path(p, max_len=34):
        home = os.path.expanduser("~")
        if p == home or p.startswith(home + os.sep):
            p = "~" + p[len(home):]
        if len(p) <= max_len:
            return p
        return "…" + p[-(max_len - 1):]

    @staticmethod
    def _result_popup(title, outdir, results):
        lines = ["已保存到：" + outdir, ""]
        for name, ok, detail in results:
            lines.append(("✓ " if ok else "✗ ") + name + "：" + detail)
        if not results:
            lines.append("未选择任何输出格式")
        messagebox.showinfo(title, "\n".join(lines))

    def _pick(self, var, kinds=None):
        types = kinds or [
            ("JPEG 图片", "*.jpg *.jpeg *.JPG *.JPEG"),
            ("其他图片", "*.png *.bmp *.tif *.tiff"),
            ("所有文件", "*.*")]
        p = filedialog.askopenfilename(filetypes=types)
        if p:
            var.set(p)

    def _pick_graded(self):
        """导入调色后图并立即展示预览。"""
        before = self.cal_graded.get()
        self._pick(self.cal_graded, [("JPEG 图片", "*.jpg *.jpeg *.JPG *.JPEG")])
        p = self.cal_graded.get()
        if not p:
            return
        try:
            img = E.read_rgb(p)
            if max(img.size) > 1400:
                s = 1400 / max(img.size)
                img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
            self.cal_graded_img = img
            self.cal_pf2_img = None  # 换了调色后图，旧复刻结果作废
            self.cal_pf3_img = None
            self._refresh_cal_preview()
        except Exception as e:
            messagebox.showerror("无法读取图片", str(e))
            self.cal_graded.set(before)

    def _refresh_cal_preview(self, scores=None):
        """按当前已有的调色后图 / PF2 复刻效果 / PF3 复刻效果刷新预览。"""
        scores = scores or {}
        labels = ["调色后图"] + [
            (f"PF{i} 复刻效果 " + scores.get(i,"")).strip() for i in (2,3)]
        if self.cal_prev.labels != labels:
            self.cal_prev.reset(labels)
        self.cal_prev.show([self.cal_graded_img, self.cal_pf2_img, self.cal_pf3_img])

    def _pick_dir(self, var):
        start = var.get().strip()
        if start and os.path.isdir(start):
            d = filedialog.askdirectory(initialdir=start)
        else:
            d = filedialog.askdirectory()
        if d:
            var.set(d)

    def _load_preview_img(self, path, limit=1400):
        img = Image.open(path).convert("RGB")
        if max(img.size) > limit:
            s = limit / max(img.size)
            img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
        return img

    def _pick_test_img(self):
        """选择原图并立刻展示在下方「原图」位置。"""
        before = self.test_img.get()
        p = filedialog.askopenfilename(filetypes=[
            ("JPEG 图片", "*.jpg *.jpeg *.JPG *.JPEG"),
            ("其他图片", "*.png *.bmp *.tif *.tiff"),
            ("所有文件", "*.*")])
        if not p:
            return
        try:
            img = self._load_preview_img(p)
        except Exception as e:
            messagebox.showerror("无法读取图片", str(e))
            return
        self.test_orig_img = img
        self.test_img.set(p)
        self.test_prev.reset(["原图", "滤镜效果"])
        self.test_prev.show([img, None])

    def _pick_test_pfs(self):
        ps = filedialog.askopenfilenames(
            filetypes=[("照片风格文件", "*.pf2 *.pf3 *.PF2 *.PF3"), ("所有文件", "*.*")])
        if ps:
            self.test_pfs = list(ps)
            self._refresh_pf_lab()

    def _refresh_pf_lab(self):
        n = len(self.test_pfs)
        if n == 0:
            self.test_pf_lab.config(text="未选择", fg="#9AA4B4")
        elif n == 1:
            self.test_pf_lab.config(text=os.path.basename(self.test_pfs[0])[:20], fg=TEXT)
        else:
            self.test_pf_lab.config(text=f"已选 {n} 个", fg=TEXT)

    # ---------- 左右并排：准备对比图 / 输出设置 ----------
    def _build_top_cards(self, f):
        top = tk.Frame(f, bg=BG)
        top.pack(fill="x", pady=(0, GUTTER))
        top.grid_columnconfigure(0, weight=1, uniform="top_cols")
        top.grid_columnconfigure(1, weight=1, uniform="top_cols")

        # 左：准备对比图（两个等宽蓝色按钮）
        wrap, c = self._card(top)
        wrap.grid(row=0, column=0, sticky="nsew", padx=(0, GUTTER // 2))
        self._card_title(c, "准备对比图")
        bf = tkfont.Font(family=FONT, size=12, weight="bold")
        bw = max(bf.measure("1.生成基准图"), bf.measure("2.导入调色后图")) + 40
        RoundedButton(c, text="1.生成基准图", command=self._gen_chart,
                      bg=CARD, width=bw).pack(anchor="w", pady=(0, 10))
        tk.Label(c, text="在其他修图软件给它加滤镜，请勿裁剪", bg=CARD, fg=SUBTEXT,
                 font=(FONT, 10), wraplength=420, justify="left").pack(anchor="w", pady=(0, 10))
        RoundedButton(c, text="2.导入调色后图", command=self._pick_graded,
                      bg=CARD, width=bw).pack(anchor="w")
        self.cal_graded_lab = tk.Label(c, text="未选择", bg=CARD, fg="#9AA4B4",
                                       font=(FONT, 10), anchor="w", height=1)
        self.cal_graded_lab.pack(anchor="w", pady=(7, 0))
        self.cal_graded.trace_add("write", lambda *_: self.cal_graded_lab.config(
            text=os.path.basename(self.cal_graded.get()) if self.cal_graded.get() else "未选择",
            fg=TEXT if self.cal_graded.get() else "#9AA4B4"))

        # 右：输出设置（底部为「3.生成滤镜」）
        wrap, c = self._card(top)
        wrap.grid(row=0, column=1, sticky="nsew", padx=(GUTTER // 2, 0))
        self._card_title(c, "输出设置")
        r = tk.Frame(c, bg=CARD)
        r.pack(fill="x", pady=(0, 8))
        tk.Label(r, text="滤镜名称", bg=CARD, fg=TEXT, font=(FONT, 11)).pack(side="left")
        self._entry(r, self.cal_title, width=18).pack(side="left", padx=8)
        r = tk.Frame(c, bg=CARD)
        r.pack(fill="x", pady=(0, 8))
        tk.Checkbutton(r, text="标准版（PF2）", variable=self.cal_pf2, bg=CARD, fg=TEXT,
                       activebackground=CARD, activeforeground=TEXT, font=(FONT, 11),
                       highlightthickness=0, bd=0, padx=2).pack(side="left", padx=(0, 6))
        tk.Checkbutton(r, text="高精度版（PF3）", variable=self.cal_pf3, bg=CARD, fg=TEXT,
                       activebackground=CARD, activeforeground=TEXT, font=(FONT, 11),
                       highlightthickness=0, bd=0, padx=2).pack(side="left", padx=6)
        r = tk.Frame(c, bg=CARD)
        r.pack(fill="x", pady=(0, 4))
        RoundedButton(r, text="选择输出目录", command=lambda: self._pick_dir(self.cal_out),
                      bg=CARD).pack(side="left")
        self.cal_out_lab = tk.Label(r, text=self._short_path(self.cal_out.get()), bg=CARD,
                                    fg=SUBTEXT, font=(FONT, 10), anchor="w")
        self.cal_out_lab.pack(side="left", padx=(8, 0))
        self.cal_out.trace_add("write", lambda *_: self.cal_out_lab.config(
            text=self._short_path(self.cal_out.get())))
        self.cal_run = RoundedButton(c, text="3.生成滤镜", command=self._cal_run,
                                     bg=CARD, height=42, radius=9)
        self.cal_run.pack(fill="x", pady=(10, 4))
        self.cal_status = tk.Label(c, text="", bg=CARD, fg=SUBTEXT, font=(FONT, 10), height=1)
        self.cal_status.pack(anchor="w")

    def _build_preview(self, f):
        self.cal_prev = BoxPreview(f, self.root, ["调色后图", "PF2 复刻效果", "PF3 复刻效果"],
                                   top_pad=0)

    def _build_test(self, f):
        wrap, bar = self._card(f, padx=10, pady=12)
        wrap.pack(fill="x", pady=(6, 6))
        actions = [
            ("1.选择图片", self._pick_test_img),
            ("2.选择滤镜（可多选）", self._pick_test_pfs),
            ("3.查看效果", self._test_run),
        ]
        labels = []
        for i, (title, callback) in enumerate(actions):
            bar.grid_columnconfigure(i, weight=1, uniform="test_actions")
            button = RoundedButton(bar, text=title, command=callback, bg=CARD)
            button.grid(row=0, column=i, sticky="ew", padx=6)
            label = tk.Label(bar, text="未选择" if i<2 else "", bg=CARD,
                             fg="#9AA4B4" if i<2 else SUBTEXT, font=(FONT,10), width=1)
            label.grid(row=1, column=i, sticky="ew", padx=6, pady=(5,0))
            labels.append(label)
        self.test_run = button
        self.test_img_lab, self.test_pf_lab, self.test_status = labels
        self.test_img.trace_add("write", lambda *_: self.test_img_lab.config(
            text=os.path.basename(self.test_img.get())[:18] if self.test_img.get() else "未选择",
            fg=TEXT if self.test_img.get() else "#9AA4B4"))
        self.test_prev = BoxPreview(f, self.root, ["原图", "滤镜效果"], top_pad=6)

    # ---------- 滤镜提取 ----------
    def _gen_chart(self):
        start = self.cal_chart_dir if os.path.isdir(self.cal_chart_dir) else os.path.expanduser("~/Desktop")
        d = filedialog.askdirectory(initialdir=start, title="选择基准图的保存位置")
        if not d:
            return
        self.cal_chart_dir = d
        p = os.path.join(d, "Calibration_Chart.jpg")
        try:
            os.makedirs(d, exist_ok=True)
            Path(p).write_bytes(R.chart_jpeg())
        except Exception as e:
            messagebox.showerror("无法保存基准图", "保存位置不可用：\n%s\n\n%s" % (d, e))
            return
        self.root.update()  # 先渲染预览再弹窗
        self.cal_status.config(text="基准图已保存")
        messagebox.showinfo("基准图已生成",
                            "已保存到：\n%s\n\n"
                            "在其他修图软件给它加滤镜后导出，请勿裁剪，\n"
                            "再回到这里点「2.导入调色后图」导入即可。" % p)

    def _cal_run(self):
        if self.cal_busy:
            return
        if not self.cal_graded.get():
            messagebox.showwarning("缺少图片", "请先导入调色后的图片")
            return
        if not self.cal_pf2.get() and not self.cal_pf3.get():
            messagebox.showwarning("未选格式", "请至少勾选一种输出格式")
            return
        self.cal_busy = True
        self.cal_run.config(state="disabled")
        threading.Thread(target=self._cal_work, daemon=True).start()

    def _cal_work(self):
        results = []
        scores = {}
        lut = None
        M = None
        curves = None
        try:
            self.cal_status.config(text="正在读取图片…")
            g, _ = E.load_chart_graded(self.cal_graded.get())
            x, y = R.chart_pair(g)
            base = self.cal_title.get().strip() or "My Style"
            if os.path.basename(base)!=base or base in (".",".."):
                raise ValueError("请使用不含路径的滤镜名称")
            def save(data, suffix):
                if not E.verify_profile(data):
                    raise ValueError("文件结构校验失败")
                path = Path(outdir)/(base+suffix)
                i = 2
                while path.exists():
                    path = Path(outdir)/f"{base}-{i}{suffix}"
                    i += 1
                with path.open("xb") as file:
                    file.write(data)
                return path, E.load_profile_transform(path)
            outdir = self.cal_out.get()
            os.makedirs(outdir, exist_ok=True)

            if self.cal_pf3.get():
                try:
                    self.cal_status.config(text="正在计算高精度版（PF3）…")
                    lut = R.direct_lut(x,y)
                    p, fn3 = save(E.build_pf3(lut,base,sharpness=4),".pf3")
                    scores[3] = replica_percent(x,y,fn3(x))
                    results.append(("高精度版（PF3）", True,
                                    f"{os.path.basename(p)} · 复刻效果 {scores[3]}"))
                except Exception as e:
                    lut = None
                    results.append(("高精度版（PF3）", False, str(e)))

            if self.cal_pf2.get():
                try:
                    self.cal_status.config(text="正在计算标准版（PF2）…")
                    model = R.fit(x,y)
                    p, fn2 = save(R.export(model,base),".pf2")
                    scores[2] = replica_percent(x,y,fn2(x))
                    M = model[0]
                    results.append(("标准版（PF2）", True,
                                    f"{os.path.basename(p)} · 复刻效果 {scores[2]}"))
                except Exception as e:
                    M = None
                    curves = None
                    results.append(("标准版（PF2）", False, str(e)))

            ca = R.original_chart()[::2,::2]
            rep3 = fn3(ca) if lut is not None else None
            rep2 = fn2(ca) if M is not None else None
            self.cal_graded_img = _to_pil(g)
            self.cal_pf2_img = _to_pil(rep2) if rep2 is not None else None
            self.cal_pf3_img = _to_pil(rep3) if rep3 is not None else None
            self.root.after(0, lambda: self._refresh_cal_preview(scores))
            self.root.after(0, lambda: self.cal_status.config(text=""))
            self.root.after(0, lambda: self._result_popup("生成完成", outdir, results))
        except Exception as e:
            self.cal_status.config(text="出错：" + str(e))
            self.root.after(0, lambda msg=str(e): messagebox.showerror("生成失败", msg))
        finally:
            self.cal_busy = False
            self.cal_run.config(state="normal")

    # ---------- 滤镜测试（多滤镜批量） ----------
    def _test_run(self):
        if self.test_busy:
            return
        if not self.test_img.get():
            messagebox.showwarning("缺少图片", "请先选择一张图片")
            return
        if not self.test_pfs:
            messagebox.showwarning("缺少滤镜", "请至少选择一个 .pf2 / .pf3 滤镜文件")
            return
        self.test_busy = True
        self.test_run.config(state="disabled")
        threading.Thread(target=self._test_work, daemon=True).start()

    def _test_work(self):
        try:
            self.test_status.config(text="正在应用滤镜…")
            a, outs, errors = E.test_filter_multi(self.test_img.get(), self.test_pfs,
                                                  skip_errors=True)
            # 完整文件名（含 .pf2 / .pf3），便于区分版本
            labels = ["原图"] + [os.path.basename(p) for p, _ in outs]
            images = [_to_pil(a)] + [_to_pil(b) for _, b in outs]
            self.root.after(0, lambda: self._show_test_results(labels, images))
            if errors:
                detail = "\n".join("✗ " + os.path.basename(p) + "：" + e for p, e in errors)
                self.root.after(0, lambda: messagebox.showwarning(
                    "部分滤镜无法应用", f"{len(errors)} 个文件读取失败：\n\n{detail}"))
            self.root.after(0, lambda: self.test_status.config(text=""))
        except Exception as e:
            self.test_status.config(text="出错：" + str(e))
            self.root.after(0, lambda: messagebox.showerror("测试失败", str(e)))
        finally:
            self.test_busy = False
            self.test_run.config(state="normal")

    def _show_test_results(self, labels, images):
        """动态重建方框并展示多滤镜结果。"""
        self.test_prev.reset(labels)
        self.test_prev.show(images)


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
