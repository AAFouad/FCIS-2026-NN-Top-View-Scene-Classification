"""
Compact modern-gray Tkinter GUI for running inference with any model in `artifacts/`.

Run with:  python gui.py   (or:  python inference.py --gui)
"""

from __future__ import annotations

import os
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk
import torch

from inference import (
    DEFAULT_ARTIFACTS_DIR,
    CheckpointInfo,
    InferenceCancelledError,
    PredictionResult,
    ScenePredictor,
    collect_image_files,
    discover_checkpoints,
    inspect_checkpoint,
)

# Soft matte slate-gray palette (easy on the eyes, low glare)
BG, CARD, INPUT, BORDER, HOVER = "#1e2228", "#272c34", "#323843", "#3d4452", "#3e4656"
ACCENT, ACCENT_H = "#5574a1", "#6687b8"
FG, MUTED, OK, ERR = "#e5e9f0", "#9aa3b2", "#7ec89b", "#e58b8b"
FONT, FONT_SM, FONT_B = ("Segoe UI", 10), ("Segoe UI", 9), ("Segoe UI", 10, "bold")


def _apply_theme(root: tk.Tk):
    root.configure(bg=BG)
    for opt, val in (("Background", INPUT), ("Foreground", FG), ("selectBackground", ACCENT), ("selectForeground", FG)):
        root.option_add(f"*TCombobox*Listbox*{opt}", val)

    s = ttk.Style(root)
    s.theme_use("clam")
    for elem, kw in (
        (".", dict(background=BG, foreground=FG, font=FONT, bordercolor=BORDER, focuscolor=ACCENT)),
        ("TFrame", dict(background=BG)),
        ("Card.TFrame", dict(background=CARD)),
        ("TLabel", dict(background=BG, foreground=FG)),
        ("Card.TLabel", dict(background=CARD, foreground=FG)),
        ("Muted.TLabel", dict(background=CARD, foreground=MUTED, font=FONT_SM)),
        ("Title.TLabel", dict(background=BG, foreground=FG, font=("Segoe UI", 13, "bold"))),
        ("Sub.TLabel", dict(background=BG, foreground=MUTED, font=FONT_SM)),
        ("TEntry", dict(fieldbackground=INPUT, foreground=FG, insertcolor=FG, bordercolor=BORDER, padding=5)),
        ("TCombobox", dict(fieldbackground=INPUT, background=INPUT, foreground=FG, arrowcolor=MUTED, bordercolor=BORDER, padding=5)),
        ("TCheckbutton", dict(background=CARD, foreground=FG, indicatorcolor=INPUT, indicatorrelief="flat")),
        ("TButton", dict(background=INPUT, foreground=FG, bordercolor=BORDER, padding=(12, 6), relief="flat")),
        ("Accent.TButton", dict(background=ACCENT, foreground=FG, bordercolor=ACCENT, font=FONT_B, padding=(14, 6))),
        ("Horizontal.TProgressbar", dict(troughcolor=INPUT, background=ACCENT, bordercolor=BG, lightcolor=ACCENT, darkcolor=ACCENT)),
        ("Treeview", dict(background=CARD, fieldbackground=CARD, foreground=FG, bordercolor=BORDER, rowheight=26)),
        ("Treeview.Heading", dict(background=INPUT, foreground=MUTED, font=("Segoe UI", 9, "bold"), relief="flat", padding=5)),
        ("Vertical.TScrollbar", dict(background=INPUT, troughcolor=CARD, bordercolor=CARD, arrowcolor=MUTED)),
        ("TPanedwindow", dict(background=BG)),
        ("TSeparator", dict(background=BORDER)),
    ):
        s.configure(elem, **kw)

    s.map("TCombobox", fieldbackground=[("readonly", INPUT), ("disabled", CARD)], foreground=[("readonly", FG), ("disabled", MUTED)], background=[("active", HOVER)])
    s.map("TCheckbutton", background=[("active", CARD)], indicatorcolor=[("selected", ACCENT)])
    s.map("TButton", background=[("active", HOVER), ("disabled", CARD)], foreground=[("disabled", MUTED)])
    s.map("Accent.TButton", background=[("active", ACCENT_H), ("disabled", CARD)], foreground=[("disabled", MUTED)])
    s.map("Treeview", background=[("selected", ACCENT)], foreground=[("selected", FG)])
    s.map("Treeview.Heading", background=[("active", HOVER)])


def _card(parent: tk.Widget, pad: int = 12) -> tuple[tk.Frame, ttk.Frame]:
    outer = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
    inner = ttk.Frame(outer, style="Card.TFrame", padding=pad)
    inner.pack(fill=tk.BOTH, expand=True)
    return outer, inner


class InferenceApp:
    def __init__(self, root: tk.Tk, artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR):
        self.root = root
        self.artifacts_dir = Path(artifacts_dir)
        self.root.title("Top-View Scene Classifier")
        self.root.geometry("920x640")
        self.root.minsize(760, 540)
        _apply_theme(self.root)

        self.checkpoints: list[CheckpointInfo] = []
        self.last_result: PredictionResult | None = None
        self.last_saved_csv: Path | None = None
        self._custom_output = False
        self._cache: tuple[str, ScenePredictor] | None = None
        self._cancel_event: threading.Event | None = None
        self._preview_photo: ImageTk.PhotoImage | None = None

        self._build_ui()
        self._refresh_models()

    def _build_ui(self):
        wrap = ttk.Frame(self.root, padding=14)
        wrap.pack(fill=tk.BOTH, expand=True)

        # Header
        hdr = ttk.Frame(wrap)
        hdr.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(hdr, text="Top-View Scene Classifier", style="Title.TLabel").pack(side=tk.LEFT)
        ttk.Label(hdr, text="Pick a model from artifacts/ and a test folder", style="Sub.TLabel").pack(side=tk.RIGHT, pady=(4, 0))

        # Setup card
        box, setup = _card(wrap, pad=12)
        box.pack(fill=tk.X, pady=(0, 10))
        setup.columnconfigure(1, weight=1)

        ttk.Label(setup, text="Model", style="Card.TLabel").grid(row=0, column=0, sticky=tk.W, padx=(0, 10), pady=4)
        self.model_var = tk.StringVar()
        self.model_combo = ttk.Combobox(setup, textvariable=self.model_var, state="readonly")
        self.model_combo.grid(row=0, column=1, sticky=tk.EW, pady=4)
        self.model_combo.bind("<<ComboboxSelected>>", lambda _e: self._sync_default_output())
        m_btns = ttk.Frame(setup, style="Card.TFrame")
        m_btns.grid(row=0, column=2, sticky=tk.E, padx=(8, 0), pady=4)
        ttk.Button(m_btns, text="Refresh", command=self._refresh_models).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(m_btns, text="Browse...", command=self._browse_checkpoint).pack(side=tk.LEFT)

        ttk.Label(setup, text="Test Folder", style="Card.TLabel").grid(row=1, column=0, sticky=tk.W, padx=(0, 10), pady=4)
        self.folder_var = tk.StringVar()
        self.folder_entry = ttk.Entry(setup, textvariable=self.folder_var)
        self.folder_entry.grid(row=1, column=1, sticky=tk.EW, pady=4)
        self.folder_entry.bind("<FocusOut>", lambda _e: self._update_folder_hint())
        self.folder_entry.bind("<Return>", lambda _e: self._update_folder_hint())
        ttk.Button(setup, text="Browse Folder...", command=self._browse_folder).grid(row=1, column=2, sticky=tk.EW, padx=(8, 0), pady=4)

        self.folder_hint_var = tk.StringVar(value="Select a folder containing test images.")
        self.folder_hint = ttk.Label(setup, textvariable=self.folder_hint_var, style="Muted.TLabel")
        self.folder_hint.grid(row=2, column=1, columnspan=2, sticky=tk.W, pady=(0, 4))

        ttk.Label(setup, text="Submission CSV", style="Card.TLabel").grid(row=3, column=0, sticky=tk.W, padx=(0, 10), pady=4)
        self.output_var = tk.StringVar()
        self.output_entry = ttk.Entry(setup, textvariable=self.output_var)
        self.output_entry.grid(row=3, column=1, sticky=tk.EW, pady=4)
        self.output_entry.bind("<KeyRelease>", lambda _e: setattr(self, "_custom_output", True))
        ttk.Button(setup, text="Browse...", command=self._browse_output_csv).grid(row=3, column=2, sticky=tk.EW, padx=(8, 0), pady=4)

        opts = ttk.Frame(setup, style="Card.TFrame")
        opts.grid(row=4, column=0, columnspan=3, sticky=tk.EW, pady=(8, 0))
        self.auto_export_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text="Auto-export CSV", variable=self.auto_export_var).pack(side=tk.LEFT)
        self.auto_info_var = tk.StringVar(value="")
        ttk.Label(opts, textvariable=self.auto_info_var, style="Muted.TLabel").pack(side=tk.LEFT, padx=(14, 0))

        self.cancel_btn = ttk.Button(opts, text="Cancel", command=self._cancel_prediction, state=tk.DISABLED)
        self.cancel_btn.pack(side=tk.RIGHT, padx=(6, 0))
        self.run_btn = ttk.Button(opts, text="Run Prediction", style="Accent.TButton", command=self._start_prediction)
        self.run_btn.pack(side=tk.RIGHT)

        # Progress + status
        self.progress = ttk.Progressbar(wrap, mode="determinate", maximum=100)
        self.progress.pack(fill=tk.X, pady=(0, 4))
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(wrap, textvariable=self.status_var, style="Sub.TLabel").pack(anchor=tk.W, pady=(0, 10))

        # Results split view
        paned = ttk.PanedWindow(wrap, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        tbl_box, tbl = _card(paned, pad=8)
        paned.add(tbl_box, weight=3)
        self.tree = ttk.Treeview(tbl, columns=("image", "label", "confidence"), show="headings", selectmode="browse")
        for col, title, w, anc in (("image", "Image", 220, tk.W), ("label", "Predicted Class", 165, tk.W), ("confidence", "Confidence", 95, tk.E)):
            self.tree.heading(col, text=title)
            self.tree.column(col, width=w, anchor=anc)
        self.tree.tag_configure("alt", background="#2c323b")
        vsb = ttk.Scrollbar(tbl, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._show_preview(int(self.tree.selection()[0])) if self.tree.selection() else None)

        side_box, side = _card(paned, pad=10)
        paned.add(side_box, weight=2)
        self.preview_label = tk.Label(side, text="Click a row to preview", bg=BG, fg=MUTED, font=FONT_SM, height=11)
        self.preview_label.pack(fill=tk.X, pady=(0, 8))
        self.top3_var = tk.StringVar()
        ttk.Label(side, textvariable=self.top3_var, style="Card.TLabel", justify=tk.LEFT).pack(fill=tk.X, pady=(0, 8))
        ttk.Separator(side, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=4)
        ttk.Label(side, text="Class Distribution", style="Muted.TLabel").pack(anchor=tk.W, pady=(2, 4))
        self.summary_text = tk.Text(
            side, height=8, width=26, state=tk.DISABLED, bg=BG, fg=FG, relief="flat",
            highlightbackground=BORDER, highlightthickness=1, font=("Consolas", 9), padx=8, pady=6,
        )
        self.summary_text.pack(fill=tk.BOTH, expand=True)

        # Export bar
        bar = ttk.Frame(wrap)
        bar.pack(fill=tk.X)
        self.save_sub_btn = ttk.Button(bar, text="Save Submission CSV As...", command=lambda: self._save_csv(False), state=tk.DISABLED)
        self.save_sub_btn.pack(side=tk.LEFT)
        self.save_det_btn = ttk.Button(bar, text="Save Detailed CSV...", command=lambda: self._save_csv(True), state=tk.DISABLED)
        self.save_det_btn.pack(side=tk.LEFT, padx=(8, 0))
        self.open_out_btn = ttk.Button(
            bar, text="Open CSV Folder", state=tk.DISABLED,
            command=lambda: os.startfile(str(self.last_saved_csv.parent)) if self.last_saved_csv and hasattr(os, "startfile") else None,
        )
        self.open_out_btn.pack(side=tk.RIGHT)

    # --- Pickers ---

    def _selected_info(self) -> CheckpointInfo | None:
        i = self.model_combo.current()
        return self.checkpoints[i] if 0 <= i < len(self.checkpoints) else None

    def _sync_default_output(self):
        info = self._selected_info()
        if not info:
            self.auto_info_var.set("")
            return
        if not (self._custom_output and self.output_var.get().strip()):
            self.output_var.set(str(Path.cwd() / f"submission_{info.path.stem}.csv"))
        dev = "CUDA" if torch.cuda.is_available() else "CPU"
        size = f"{info.img_size}px" if info.img_size else "auto"
        self.auto_info_var.set(f"Auto: {dev}  ·  TTA {info.default_tta}  ·  {size}")

    def _refresh_models(self):
        self.checkpoints = discover_checkpoints(self.artifacts_dir)
        labels = [c.label for c in self.checkpoints]
        self.model_combo["values"] = labels
        if labels:
            if self.model_var.get() not in labels:
                self.model_combo.current(0)
            self._sync_default_output()
            self.status_var.set(f"Found {len(self.checkpoints)} model(s) in {self.artifacts_dir}.")
        else:
            self.model_var.set("")
            self.status_var.set(f"No checkpoints found in {self.artifacts_dir}.")

    def _browse_checkpoint(self):
        p = filedialog.askopenfilename(
            title="Select Model Checkpoint",
            initialdir=str(self.artifacts_dir if self.artifacts_dir.exists() else Path.cwd()),
            filetypes=[("Model checkpoints", "*.pt *.pth"), ("All files", "*.*")],
        )
        if not p:
            return
        chosen = Path(p)
        resolved = [c.path.resolve() for c in self.checkpoints]
        if chosen.resolve() in resolved:
            self.model_combo.current(resolved.index(chosen.resolve()))
        else:
            self.checkpoints.append(inspect_checkpoint(chosen))
            self.model_combo["values"] = [c.label for c in self.checkpoints]
            self.model_combo.current(len(self.checkpoints) - 1)
        self._sync_default_output()
        self.status_var.set(f"Selected checkpoint: {chosen.name}")

    def _browse_folder(self):
        cur = self.folder_var.get().strip()
        folder = filedialog.askdirectory(title="Select Test Folder", initialdir=cur if cur and Path(cur).is_dir() else str(Path.cwd()))
        if folder:
            self.folder_var.set(folder)
            self._update_folder_hint()

    def _browse_output_csv(self):
        cur = self.output_var.get().strip()
        out = filedialog.asksaveasfilename(
            title="Submission CSV Output Path",
            initialdir=str(Path(cur).parent) if cur else str(Path.cwd()),
            initialfile=Path(cur).name if cur else "submission.csv",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if out:
            self.output_var.set(out)
            self._custom_output = True

    def _update_folder_hint(self):
        folder = self.folder_var.get().strip()
        if not folder:
            self.folder_hint_var.set("Select a folder containing test images.")
            self.folder_hint.configure(foreground=MUTED)
            return
        try:
            paths, _, resolved = collect_image_files(folder)
            self.folder_hint_var.set(f"Found {len(paths):,} image(s) in {resolved}")
            self.folder_hint.configure(foreground=OK)
        except Exception as exc:
            self.folder_hint_var.set(str(exc))
            self.folder_hint.configure(foreground=ERR)

    # --- Inference execution ---

    def _set_running(self, running: bool):
        st = tk.DISABLED if running else tk.NORMAL
        for w in (self.run_btn, self.folder_entry, self.output_entry):
            w.configure(state=st)
        self.model_combo.configure(state=tk.DISABLED if running else "readonly")
        self.cancel_btn.configure(state=tk.NORMAL if running else tk.DISABLED)
        if running:
            for b in (self.save_sub_btn, self.save_det_btn, self.open_out_btn):
                b.configure(state=tk.DISABLED)

    def _start_prediction(self):
        info = self._selected_info()
        ckpt = info.path if info else None
        folder = self.folder_var.get().strip()
        if not ckpt or not folder:
            messagebox.showwarning("Missing Input", "Please select both a model and a test folder.")
            return
        try:
            collect_image_files(folder)
        except Exception as exc:
            messagebox.showerror("Invalid Folder", str(exc))
            return

        self.last_result = None
        self.tree.delete(*self.tree.get_children())
        self._preview_photo = None
        self.preview_label.configure(image="", text="Click a row to preview", height=11)
        self.top3_var.set("")
        self._set_summary("")

        self._cancel_event = threading.Event()
        self._set_running(True)
        self.progress.configure(mode="indeterminate", value=0)
        self.progress.start(12)
        self.status_var.set(f"Loading {ckpt.name}...")

        threading.Thread(target=self._worker, args=(ckpt, Path(folder), self._cancel_event), daemon=True).start()

    def _cancel_prediction(self):
        if self._cancel_event:
            self._cancel_event.set()
            self.status_var.set("Cancelling...")
            self.cancel_btn.configure(state=tk.DISABLED)

    def _worker(self, ckpt: Path, folder: Path, cancel: threading.Event):
        try:
            key = str(ckpt.resolve())
            pred = self._cache[1] if self._cache and self._cache[0] == key else ScenePredictor(ckpt, device="auto", artifacts_dir=self.artifacts_dir)
            self._cache = (key, pred)
            if cancel.is_set():
                raise InferenceCancelledError()

            msg = f"Running {pred.display_arch} ({pred.img_size}px, {pred.device}, TTA: {pred.default_tta}, {pred.norm_source})..."
            self.root.after(0, lambda m=msg: (self.progress.stop(), self.progress.configure(mode="determinate", value=0), self.status_var.set(m)))
            res = pred.predict_folder(
                folder,
                tta_mode="auto",
                progress_callback=lambda d, t, m: self.root.after(0, lambda p=(100.0 * d / t if t else 100.0), s=m: (self.progress.configure(value=p), self.status_var.set(s))),
                cancel_event=cancel,
            )
            self.root.after(0, lambda r=res: self._on_prediction_done(r))
        except InferenceCancelledError:
            self.root.after(0, lambda: self._reset_bar("Prediction cancelled."))
        except Exception as exc:
            err = str(exc)
            self.root.after(0, lambda m=err: (self._reset_bar("Prediction failed."), messagebox.showerror("Error", m)))

    def _reset_bar(self, msg: str):
        self.progress.stop()
        self.progress.configure(mode="determinate", value=0)
        self._set_running(False)
        self.status_var.set(msg)

    def _on_prediction_done(self, result: PredictionResult):
        self.progress.stop()
        self.progress.configure(mode="determinate", value=100)
        self._set_running(False)
        self.last_result = result

        for i, r in enumerate(result.records):
            self.tree.insert("", tk.END, iid=str(i), values=(r["filename"], r["label"], f"{r['confidence'] * 100:.1f}%"), tags=("alt",) if i % 2 else ())

        counts = [f"{cls:<19s} {cnt:>5d}" for cls, cnt in sorted(result.class_counts().items(), key=lambda x: (-x[1], x[0]))]
        self._set_summary("\n".join(counts))
        self.save_sub_btn.configure(state=tk.NORMAL)
        self.save_det_btn.configure(state=tk.NORMAL)

        saved_note = ""
        if self.auto_export_var.get():
            out = Path(self.output_var.get().strip() or f"submission_{result.checkpoint_path.stem}.csv")
            try:
                self.last_saved_csv = result.save_submission_csv(out).resolve()
                self.output_var.set(str(self.last_saved_csv))
                self.open_out_btn.configure(state=tk.NORMAL)
                saved_note = f"  |  Saved: {self.last_saved_csv.name}"
            except Exception as exc:
                messagebox.showerror("Auto-Export Failed", str(exc))

        self.status_var.set(f"Done: {len(result.records):,} images in {result.elapsed_sec:.2f}s [{result.display_arch}, {result.device}, TTA: {result.tta_mode}]{saved_note}")
        if result.records:
            self.tree.selection_set("0")
            self._show_preview(0)

    # --- Preview & exports ---

    def _set_summary(self, text: str):
        self.summary_text.configure(state=tk.NORMAL)
        self.summary_text.delete("1.0", tk.END)
        self.summary_text.insert("1.0", text)
        self.summary_text.configure(state=tk.DISABLED)

    def _show_preview(self, idx: int):
        if not self.last_result or not (0 <= idx < len(self.last_result.records)):
            return
        rec = self.last_result.records[idx]
        try:
            with Image.open(rec["path"]) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                img.thumbnail((210, 210), Image.Resampling.LANCZOS)
                self._preview_photo = ImageTk.PhotoImage(img)
            self.preview_label.configure(image=self._preview_photo, text="", height=0)
        except Exception as exc:
            self._preview_photo = None
            self.preview_label.configure(image="", text=f"Preview unavailable:\n{exc}", height=11)
        self.top3_var.set("\n".join([rec["filename"], ""] + [f"{r}. {c}: {p * 100:.1f}%" for r, (c, p) in enumerate(rec["top3"], 1)]))

    def _save_csv(self, detailed: bool):
        if not self.last_result:
            return
        prefix = "detailed" if detailed else "submission"
        out = filedialog.asksaveasfilename(
            title=f"Save {'Detailed' if detailed else 'Submission'} CSV",
            initialfile=f"{prefix}_{self.last_result.checkpoint_path.stem}.csv",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not out:
            return
        saved = (self.last_result.save_detailed_csv(out) if detailed else self.last_result.save_submission_csv(out)).resolve()
        if not detailed:
            self.last_saved_csv = saved
            self.output_var.set(str(saved))
            self.open_out_btn.configure(state=tk.NORMAL)
        self.status_var.set(f"Saved CSV to {saved}")


def launch_gui(artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR):
    root = tk.Tk()
    InferenceApp(root, artifacts_dir=artifacts_dir)
    root.mainloop()


if __name__ == "__main__":
    launch_gui()
