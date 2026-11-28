"""Reusable presentation components for the desktop application."""

from __future__ import annotations

import math
from collections.abc import Sequence

import customtkinter as ctk
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from PIL import Image

from ui.processing import AlgorithmProcessingResult

BACKGROUND = "#111318"
CARD = "#191c23"
PLOT_BACKGROUND = "#14171d"
TEXT = "#eef0f4"
MUTED = "#858c99"
ACCENT = "#66c4b8"
BORDER = "#2a2e38"
ALGORITHM_COLORS = {
    "Gaussian": "#66c4b8",
    "Butterworth": "#e6a76c",
}


def draw_metric_comparison(
    figure: Figure,
    results: Sequence[AlgorithmProcessingResult],
    labels: Sequence[str] | None = None,
) -> tuple[Axes, ...]:
    """Render one bar per actual algorithm result in each metric chart."""
    figure.clear()
    if not results:
        axes = figure.add_subplot(111)
        axes.set_facecolor(CARD)
        axes.text(
            0.5,
            0.5,
            "Run processing to compare metrics.",
            color=MUTED,
            ha="center",
            va="center",
            transform=axes.transAxes,
        )
        axes.set_axis_off()
        return (axes,)
    display_labels = (
        tuple(result.algorithm for result in results)
        if labels is None
        else tuple(labels)
    )
    if len(display_labels) != len(results):
        raise ValueError("labels must match the number of results")

    chart_specs = (
        ("Processing time", "Seconds", "processing_time_seconds"),
        ("Edge density", "Percent (%)", "edge_density_percent"),
        ("Mean absolute response", "Response intensity", "mean_absolute_response"),
        (
            "Response standard deviation",
            "Response intensity",
            "response_standard_deviation",
        ),
    )
    axes_grid = figure.subplots(2, 2)
    axes = tuple(axes_grid.flat)
    positions = np.arange(len(results))
    legend_algorithms = tuple(dict.fromkeys(result.algorithm for result in results))
    for axis, (title, ylabel, attribute) in zip(axes, chart_specs):
        axis.set_facecolor(CARD)
        handles: list[Patch] = []
        for position, result in zip(positions, results):
            value = float(getattr(result, attribute))
            color = ALGORITHM_COLORS[result.algorithm]
            bars = axis.bar(
                position,
                value,
                color=color,
                width=0.58,
            )
            axis.annotate(
                f"{value:.4g}",
                (bars[0].get_x() + bars[0].get_width() / 2, value),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=TEXT,
                fontsize=8,
            )
        handles.extend(
            Patch(color=ALGORITHM_COLORS[algorithm], label=algorithm)
            for algorithm in legend_algorithms
        )
        axis.set_xticks(positions)
        axis.set_xticklabels(display_labels)
        axis.set_title(title, color=TEXT, fontsize=11, loc="left")
        axis.set_ylabel(ylabel, color=MUTED, fontsize=9)
        axis.set_xlabel("Processing configuration", color=MUTED, fontsize=9)
        axis.tick_params(colors=MUTED, labelsize=8)
        axis.tick_params(axis="x", labelrotation=15)
        axis.grid(axis="y", color=BORDER, alpha=0.6, linewidth=0.7)
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_color(BORDER)
        axis.legend(handles=handles, frameon=False, labelcolor=TEXT, fontsize=8)
    figure.tight_layout(pad=2.0)
    return axes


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
        columns = min(2, len(images))
        rows = math.ceil(len(images) / columns)
        for index, (image, title) in enumerate(images, start=1):
            axes = self.figure.add_subplot(rows, columns, index)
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


class ComparisonCharts(ctk.CTkFrame):
    """Dark-themed charts for the statistics from the current processing run."""

    def __init__(self, master: object) -> None:
        super().__init__(
            master,
            fg_color=CARD,
            border_color=BORDER,
            border_width=1,
            corner_radius=10,
        )
        self.grid_columnconfigure(0, weight=1)
        self.figure = Figure(
            figsize=(8.4, 5.2),
            dpi=90,
            facecolor=BACKGROUND,
            layout="tight",
        )
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.configure(
            background=BACKGROUND,
            highlightthickness=0,
            borderwidth=0,
        )
        self.canvas_widget.grid(row=0, column=0, sticky="ew", padx=8, pady=8)
        self.show_empty_state()

    def show_empty_state(self) -> None:
        draw_metric_comparison(self.figure, ())
        self.canvas.draw_idle()

    def show_results(
        self,
        results: Sequence[AlgorithmProcessingResult],
        labels: Sequence[str] | None = None,
    ) -> None:
        draw_metric_comparison(self.figure, results, labels=labels)
        self.canvas.draw_idle()
