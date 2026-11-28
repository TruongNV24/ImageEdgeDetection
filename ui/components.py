"""Reusable presentation components for the desktop application."""

from __future__ import annotations

from collections.abc import Sequence

import customtkinter as ctk
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image

BACKGROUND = "#111318"
CARD = "#191c23"
PLOT_BACKGROUND = "#14171d"
TEXT = "#eef0f4"
MUTED = "#858c99"
ACCENT = "#66c4b8"
BORDER = "#2a2e38"


class ImagePanel(ctk.CTkFrame):
    """A titled Matplotlib image area with a useful pre-processing state."""

    def __init__(
        self,
        master: object,
        title: str,
        empty_message: str,
        *,
        image_size: tuple[float, float] = (2.8, 2.1),
    ) -> None:
        super().__init__(
            master,
            fg_color=CARD,
            border_color=BORDER,
            border_width=1,
            corner_radius=10,
        )
        self.grid_columnconfigure(0, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 0))
        ctk.CTkLabel(
            header,
            text=title,
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=TEXT,
            anchor="w",
        ).pack(side="left", fill="x", expand=True)
        self.detail_label = ctk.CTkLabel(
            header,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=MUTED,
        )
        self.detail_label.pack(side="right")

        self.figure = Figure(
            figsize=image_size,
            dpi=90,
            facecolor=PLOT_BACKGROUND,
            layout="tight",
        )
        self.axes = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.configure(
            background=PLOT_BACKGROUND,
            highlightthickness=0,
            borderwidth=0,
        )
        self.canvas_widget.grid(
            row=1, column=0, sticky="nsew", padx=10, pady=(8, 12)
        )
        self.grid_rowconfigure(1, weight=1)
        self.show_empty_state(empty_message)

    def show_empty_state(self, message: str) -> None:
        self.figure.clear()
        self.axes = self.figure.add_subplot(111)
        self.axes.set_facecolor(PLOT_BACKGROUND)
        self.axes.text(
            0.5,
            0.53,
            message,
            color=MUTED,
            fontsize=10,
            ha="center",
            va="center",
            wrap=True,
            transform=self.axes.transAxes,
        )
        self.axes.text(
            0.5,
            0.4,
            "Waiting for processing",
            color="#656c78",
            fontsize=8,
            ha="center",
            va="center",
            transform=self.axes.transAxes,
        )
        self.axes.set_xticks([])
        self.axes.set_yticks([])
        for spine in self.axes.spines.values():
            spine.set_visible(False)
        self.detail_label.configure(text="")
        self.canvas.draw_idle()

    def show_image(self, image: Image.Image, detail: str = "") -> None:
        self.show_array(np.asarray(image), detail=detail)

    def show_array(
        self,
        image: np.ndarray,
        *,
        cmap: str = "gray",
        detail: str = "",
    ) -> None:
        self.show_arrays(((image, ""),), cmap=cmap, detail=detail)

    def show_arrays(
        self,
        images: Sequence[tuple[np.ndarray, str]],
        *,
        cmap: str = "gray",
        detail: str = "",
    ) -> None:
        if not images:
            raise ValueError("at least one image is required")
        self.figure.clear()
        for index, (image, title) in enumerate(images, start=1):
            axes = self.figure.add_subplot(1, len(images), index)
            axes.set_facecolor(PLOT_BACKGROUND)
            axes.imshow(image, cmap=cmap, interpolation="nearest")
            axes.set_xticks([])
            axes.set_yticks([])
            for spine in axes.spines.values():
                spine.set_visible(False)
            if title:
                axes.set_title(title, color=TEXT, fontsize=9, pad=5)
            self.axes = axes
        self.detail_label.configure(text=detail)
        self.canvas.draw_idle()
