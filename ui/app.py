"""CustomTkinter desktop application for exploring edge-detection inputs."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from threading import Thread
from tkinter import StringVar, filedialog, messagebox
from typing import cast

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageOps

from algorithms.preprocessing import (
    PreprocessingConfig,
    PreprocessingMode,
    PreprocessingSelection,
    make_preprocessing_config,
)
from run_experiments import (
    DEFAULT_OUTPUT_DIR,
    ExperimentReport,
    build_experiment_plan,
    run_all_experiments,
)
from ui.components import (
    ACCENT,
    BACKGROUND,
    BORDER,
    CARD,
    MUTED,
    TEXT,
    ComparisonCharts,
    ImagePanel,
)
from ui.dataset import CATEGORIES, DatasetSnapshot, discover_dataset, load_rgb_image
from ui.exports import export_processing_csv, save_processing_images
from ui.processing import (
    AlgorithmProcessingResult,
    AlgorithmMode,
    ImageProcessingResult,
    PreprocessingComparisonResult,
    compare_preprocessing,
    prepare_image_details,
    prepare_image_preview,
    process_image,
)

PAGE_BACKGROUND = "#15181f"
SELECTED = "#202d34"
LOGGER = logging.getLogger(__name__)
PREPROCESSING_METHOD_OPTIONS = (
    ("None", "none"),
    ("Median Blur", "median"),
    ("Gaussian Blur (spatial)", "gaussian"),
    ("Bilateral Filter", "bilateral"),
    ("Brightness + Contrast", "brightness_contrast"),
    ("Gamma Correction", "gamma"),
    ("CLAHE", "clahe"),
)
PREPROCESSING_LABEL_TO_ID = dict(PREPROCESSING_METHOD_OPTIONS)
PREPROCESSING_ID_TO_LABEL = {
    method: label for label, method in PREPROCESSING_METHOD_OPTIONS
}
PREPROCESSING_PARAMETERS: dict[str, tuple[tuple[str, str, str, bool], ...]] = {
    "median": (("kernel_size", "Kernel", "3", True),),
    "gaussian": (
        ("kernel_size", "Kernel", "5", True),
        ("sigma", "Sigma", "0", False),
    ),
    "bilateral": (
        ("diameter", "Diameter", "9", True),
        ("sigma_color", "Sigma color", "75", False),
        ("sigma_space", "Sigma space", "75", False),
    ),
    "brightness_contrast": (
        ("brightness", "Brightness", "0", False),
        ("contrast", "Contrast", "1", False),
    ),
    "gamma": (("gamma", "Gamma", "1", False),),
    "clahe": (
        ("clip_limit", "Clip limit", "2", False),
        ("tile_grid_size", "Tile grid", "8", True),
    ),
}
ProcessingOutput = ImageProcessingResult | PreprocessingComparisonResult
SUPPORTED_FILE_TYPES = (
    ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
    ("All files", "*.*"),
)


class ImageEdgeDetectionApp:
    """Application window, navigation, controls, and image processing."""

    def __init__(self) -> None:
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.root = ctk.CTk()
        self.root.title("ImageEdgeDetection | Scientific Image Studio")
        self.root.geometry("1440x960")
        self.root.minsize(1120, 740)
        self.root.configure(fg_color=BACKGROUND)
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_rowconfigure(0, weight=1)

        self.snapshot: DatasetSnapshot = discover_dataset()
        self.current_page = "processing"
        self.selected_image_path: Path | None = None
        self.selected_image: Image.Image | None = None
        self.selected_algorithm: AlgorithmMode = "Gaussian"
        self.showing_preprocessing_comparison = False
        self.cutoff_radius = 60.0
        self.butterworth_order = 2
        self.thumbnail_cards: dict[Path, ctk.CTkFrame] = {}
        self.thumbnail_images: list[ctk.CTkImage] = []
        self.original_panel: ImagePanel | None = None
        self.processing_output: ProcessingOutput | None = None
        self.result_panels: dict[str, ImagePanel] = {}
        self.comparison_panels: dict[str, ImagePanel] = {}
        self.statistics_values: dict[str, dict[str, ctk.CTkLabel]] = {}
        self.statistics_notes: dict[str, dict[str, ctk.CTkLabel]] = {}
        self.preprocessing_mode_var = StringVar(value="OFF")
        self.preprocessing_method_var = StringVar(value="None")
        self.preprocessing_analysis_label: ctk.CTkLabel | None = None
        self.preview_preprocessing_selection: PreprocessingSelection | None = None
        self.preprocessing_parameter_vars: dict[str, StringVar] = {}
        self.preprocessing_parameter_entries: list[ctk.CTkEntry] = []
        self.comparison_charts: ComparisonCharts | None = None
        self._run_sequence = 0
        self._active_run_id: int | None = None
        self._experiment_running = False
        self._export_in_progress = False
        self.status_var = StringVar(value="Choose a dataset image or open a file.")
        self.cutoff_text = StringVar(value="60")
        self.order_text = StringVar(value="2")

        self._build_sidebar()
        self._build_content()
        self._show_page("processing")
        self._update_action_states()

    def _build_sidebar(self) -> None:
        sidebar = ctk.CTkScrollableFrame(
            self.root,
            width=264,
            height=940,
            fg_color="#161920",
            corner_radius=0,
            border_color=BORDER,
            border_width=0,
            scrollbar_button_color="#333945",
            scrollbar_button_hover_color="#49515f",
        )
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_columnconfigure(0, weight=1)

        brand = ctk.CTkFrame(sidebar, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="ew", padx=22, pady=(27, 24))
        ctk.CTkLabel(
            brand,
            text="IE",
            width=38,
            height=38,
            corner_radius=10,
            fg_color="#203d3b",
            text_color=ACCENT,
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(side="left", padx=(0, 11))
        brand_copy = ctk.CTkFrame(brand, fg_color="transparent")
        brand_copy.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(
            brand_copy,
            text="ImageEdge",
            text_color=TEXT,
            font=ctk.CTkFont(size=17, weight="bold"),
            anchor="w",
        ).pack(anchor="w")
        ctk.CTkLabel(
            brand_copy,
            text="SCIENTIFIC IMAGE STUDIO",
            text_color=MUTED,
            font=ctk.CTkFont(size=9, weight="bold"),
            anchor="w",
        ).pack(anchor="w", pady=(2, 0))

        ctk.CTkLabel(
            sidebar,
            text="WORKSPACE",
            text_color=MUTED,
            font=ctk.CTkFont(size=10, weight="bold"),
            anchor="w",
        ).grid(row=1, column=0, sticky="ew", padx=22, pady=(0, 8))
        self.dataset_nav = self._nav_button(
            sidebar, "Dataset Explorer", lambda: self._show_page("dataset")
        )
        self.dataset_nav.grid(row=2, column=0, sticky="ew", padx=12, pady=3)
        self.processing_nav = self._nav_button(
            sidebar, "Image Processing", lambda: self._show_page("processing")
        )
        self.processing_nav.grid(row=3, column=0, sticky="ew", padx=12, pady=3)

        ctk.CTkFrame(sidebar, height=1, fg_color=BORDER).grid(
            row=4, column=0, sticky="ew", padx=18, pady=17
        )
        ctk.CTkLabel(
            sidebar,
            text="INPUT IMAGE",
            text_color=MUTED,
            font=ctk.CTkFont(size=10, weight="bold"),
            anchor="w",
        ).grid(row=5, column=0, sticky="ew", padx=22, pady=(0, 8))
        ctk.CTkButton(
            sidebar,
            text="＋   Choose image",
            anchor="w",
            height=38,
            fg_color="#232731",
            hover_color="#2b303b",
            border_color=BORDER,
            border_width=1,
            text_color=TEXT,
            command=self._choose_external_image,
        ).grid(row=6, column=0, sticky="ew", padx=16, pady=(0, 5))
        ctk.CTkLabel(
            sidebar,
            text="Or select a thumbnail in Dataset Explorer",
            text_color=MUTED,
            font=ctk.CTkFont(size=10),
            wraplength=220,
            justify="left",
        ).grid(row=7, column=0, sticky="ew", padx=22, pady=(0, 5))

        ctk.CTkFrame(sidebar, height=1, fg_color=BORDER).grid(
            row=8, column=0, sticky="ew", padx=18, pady=15
        )
        ctk.CTkLabel(
            sidebar,
            text="PROCESSING SETUP",
            text_color=MUTED,
            font=ctk.CTkFont(size=10, weight="bold"),
            anchor="w",
        ).grid(row=9, column=0, sticky="ew", padx=22, pady=(0, 9))
        ctk.CTkLabel(
            sidebar,
            text="Algorithm",
            text_color=TEXT,
            font=ctk.CTkFont(size=12, weight="bold"),
            anchor="w",
        ).grid(row=10, column=0, sticky="ew", padx=18, pady=(0, 6))
        self.algorithm_selector = ctk.CTkSegmentedButton(
            sidebar,
            values=["Gaussian", "Butterworth", "Compare"],
            command=self._on_algorithm_change,
            selected_color="#28645d",
            selected_hover_color="#31766d",
            unselected_color="#232731",
            unselected_hover_color="#2b303b",
            text_color=TEXT,
            font=ctk.CTkFont(size=11, weight="bold"),
            corner_radius=8,
            height=34,
        )
        self.algorithm_selector.set(self.selected_algorithm)
        self.algorithm_selector.grid(
            row=11, column=0, sticky="ew", padx=16, pady=(0, 14)
        )

        self._build_parameter_controls(sidebar)

    @staticmethod
    def _nav_button(
        master: ctk.CTkFrame, label: str, command: object
    ) -> ctk.CTkButton:
        return ctk.CTkButton(
            master,
            text=label,
            anchor="w",
            height=38,
            fg_color="transparent",
            hover_color="#222630",
            text_color="#b7bdc8",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=command,
        )

    def _build_parameter_controls(self, sidebar: ctk.CTkFrame) -> None:
        ctk.CTkLabel(
            sidebar,
            text="Cutoff radius  R",
            text_color=TEXT,
            font=ctk.CTkFont(size=12, weight="bold"),
            anchor="w",
        ).grid(row=12, column=0, sticky="ew", padx=18, pady=(0, 4))

        cutoff_row = ctk.CTkFrame(sidebar, fg_color="transparent")
        cutoff_row.grid(row=13, column=0, sticky="ew", padx=16)
        cutoff_row.grid_columnconfigure(0, weight=1)
        self.cutoff_slider = ctk.CTkSlider(
            cutoff_row,
            from_=1,
            to=256,
            number_of_steps=2550,
            command=self._on_cutoff_slider,
            progress_color=ACCENT,
            button_color=ACCENT,
            button_hover_color="#7cdbcf",
            height=14,
        )
        self.cutoff_slider.set(self.cutoff_radius)
        self.cutoff_slider.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.cutoff_entry = ctk.CTkEntry(
            cutoff_row,
            width=62,
            height=30,
            textvariable=self.cutoff_text,
            justify="center",
            border_color=BORDER,
            fg_color="#20232b",
            text_color=TEXT,
        )
        self.cutoff_entry.grid(row=0, column=1)
        self.cutoff_entry.bind("<Return>", self._commit_cutoff)
        self.cutoff_entry.bind("<FocusOut>", self._commit_cutoff)
        ctk.CTkLabel(
            cutoff_row,
            text="1 – 256",
            text_color=MUTED,
            font=ctk.CTkFont(size=10),
        ).grid(row=1, column=0, sticky="w", pady=(5, 0))

        order_header = ctk.CTkFrame(sidebar, fg_color="transparent")
        order_header.grid(row=14, column=0, sticky="ew", padx=18, pady=(13, 4))
        order_header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            order_header,
            text="Butterworth order  n",
            text_color=TEXT,
            font=ctk.CTkFont(size=12, weight="bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="w")
        self.order_entry = ctk.CTkEntry(
            order_header,
            width=48,
            height=27,
            textvariable=self.order_text,
            justify="center",
            border_color=BORDER,
            fg_color="#20232b",
            text_color=TEXT,
        )
        self.order_entry.grid(row=0, column=1)
        self.order_entry.bind("<Return>", self._commit_order)
        self.order_entry.bind("<FocusOut>", self._commit_order)
        self.order_slider = ctk.CTkSlider(
            sidebar,
            from_=1,
            to=10,
            number_of_steps=9,
            command=self._on_order_slider,
            progress_color=ACCENT,
            button_color=ACCENT,
            button_hover_color="#7cdbcf",
            height=14,
        )
        self.order_slider.set(self.butterworth_order)
        self.order_slider.grid(row=15, column=0, sticky="ew", padx=18, pady=(2, 0))
        ctk.CTkLabel(
            sidebar,
            text="Integer values 1 – 10",
            text_color=MUTED,
            font=ctk.CTkFont(size=10),
            anchor="w",
        ).grid(row=16, column=0, sticky="ew", padx=18, pady=(3, 0))
        self._update_order_control_state()

        self._build_preprocessing_controls(sidebar)
        self.run_button = ctk.CTkButton(
            sidebar,
            text="Run processing",
            height=42,
            fg_color="#317e73",
            hover_color="#398f83",
            text_color="#f5fffd",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._run_processing,
        )
        self.run_button.grid(row=23, column=0, sticky="ew", padx=16, pady=(10, 8))
        self.reset_button = ctk.CTkButton(
            sidebar,
            text="Reset",
            height=34,
            fg_color="transparent",
            hover_color="#242832",
            border_color=BORDER,
            border_width=1,
            text_color="#bdc2cc",
            command=self._reset,
        )
        self.reset_button.grid(row=24, column=0, sticky="ew", padx=16, pady=(0, 14))
        ctk.CTkLabel(
            sidebar,
            text="FREQUENCY-DOMAIN PROCESSING",
            text_color="#707784",
            font=ctk.CTkFont(size=9, weight="bold"),
        ).grid(row=25, column=0, sticky="w", padx=20, pady=(0, 17))

    def _build_preprocessing_controls(
        self, sidebar: ctk.CTkScrollableFrame
    ) -> None:
        ctk.CTkFrame(sidebar, height=1, fg_color=BORDER).grid(
            row=17, column=0, sticky="ew", padx=18, pady=(15, 13)
        )
        ctk.CTkLabel(
            sidebar,
            text="OPTIONAL PREPROCESSING",
            text_color=MUTED,
            font=ctk.CTkFont(size=10, weight="bold"),
            anchor="w",
        ).grid(row=18, column=0, sticky="ew", padx=18, pady=(0, 7))
        self.preprocessing_mode_selector = ctk.CTkSegmentedButton(
            sidebar,
            values=["OFF", "MANUAL", "AUTOMATIC"],
            variable=self.preprocessing_mode_var,
            command=self._on_preprocessing_mode_change,
            selected_color="#28645d",
            selected_hover_color="#31766d",
            unselected_color="#232731",
            unselected_hover_color="#2b303b",
            text_color=TEXT,
            font=ctk.CTkFont(size=10, weight="bold"),
            corner_radius=8,
            height=32,
        )
        self.preprocessing_mode_selector.grid(
            row=19, column=0, sticky="ew", padx=16, pady=(0, 9)
        )
        self.preprocessing_method_menu = ctk.CTkOptionMenu(
            sidebar,
            values=[label for label, _ in PREPROCESSING_METHOD_OPTIONS],
            variable=self.preprocessing_method_var,
            command=self._on_preprocessing_method_change,
            fg_color="#232731",
            button_color="#303641",
            button_hover_color="#3c4451",
            dropdown_fg_color="#232731",
            dropdown_hover_color="#303641",
            text_color=TEXT,
            font=ctk.CTkFont(size=11),
            height=32,
        )
        self.preprocessing_method_menu.grid(
            row=20, column=0, sticky="ew", padx=16, pady=(0, 5)
        )
        self.preprocessing_parameters_frame = ctk.CTkFrame(
            sidebar,
            fg_color="#1b1f27",
            corner_radius=8,
            border_color=BORDER,
            border_width=1,
        )
        self.preprocessing_parameters_frame.grid(
            row=21, column=0, sticky="ew", padx=16, pady=(3, 1)
        )
        self.preprocessing_parameters_frame.grid_columnconfigure(1, weight=1)
        self._rebuild_preprocessing_parameter_entries("none")
        self.preprocessing_analysis_label = ctk.CTkLabel(
            sidebar,
            text="Select an image to analyze its conditions.",
            text_color=MUTED,
            font=ctk.CTkFont(size=10),
            anchor="w",
            justify="left",
            wraplength=220,
        )
        self.preprocessing_analysis_label.grid(
            row=22, column=0, sticky="ew", padx=18, pady=(6, 2)
        )
        self._update_preprocessing_control_state()

    def _rebuild_preprocessing_parameter_entries(self, method: str) -> None:
        for child in self.preprocessing_parameters_frame.winfo_children():
            child.destroy()
        self.preprocessing_parameter_vars.clear()
        self.preprocessing_parameter_entries.clear()
        fields = PREPROCESSING_PARAMETERS.get(method, ())
        if not fields:
            ctk.CTkLabel(
                self.preprocessing_parameters_frame,
                text="No method parameters",
                text_color=MUTED,
                font=ctk.CTkFont(size=10),
                anchor="w",
            ).grid(row=0, column=0, columnspan=2, sticky="w", padx=10, pady=8)
            return

        for row, (name, label, default, _is_integer) in enumerate(fields):
            ctk.CTkLabel(
                self.preprocessing_parameters_frame,
                text=label,
                text_color=MUTED,
                font=ctk.CTkFont(size=10),
                anchor="w",
            ).grid(row=row, column=0, sticky="w", padx=(9, 5), pady=4)
            value = StringVar(value=default)
            entry = ctk.CTkEntry(
                self.preprocessing_parameters_frame,
                width=78,
                height=27,
                textvariable=value,
                justify="center",
                border_color=BORDER,
                fg_color="#20232b",
                text_color=TEXT,
            )
            entry.grid(row=row, column=1, sticky="e", padx=8, pady=4)
            entry.bind("<Return>", self._on_preprocessing_configuration_changed)
            entry.bind("<FocusOut>", self._on_preprocessing_configuration_changed)
            self.preprocessing_parameter_vars[name] = value
            self.preprocessing_parameter_entries.append(entry)

    def _on_preprocessing_method_change(self, label: str) -> None:
        method = PREPROCESSING_LABEL_TO_ID.get(label)
        if method is None:
            self.status_var.set(f"Unsupported preprocessing method: {label}")
            return
        self._rebuild_preprocessing_parameter_entries(method)
        self._on_preprocessing_configuration_changed()

    def _current_preprocessing_mode(self) -> PreprocessingMode:
        modes: dict[str, PreprocessingMode] = {
            "OFF": "off",
            "MANUAL": "manual",
            "AUTOMATIC": "automatic",
        }
        mode = modes.get(self.preprocessing_mode_var.get())
        if mode is None:
            raise ValueError(
                f"unsupported preprocessing mode: {self.preprocessing_mode_var.get()}"
            )
        return mode

    def _current_preprocessing_config(
        self,
        *,
        enabled: bool | None = None,
    ) -> PreprocessingConfig:
        is_enabled = (
            self._current_preprocessing_mode() == "manual"
            if enabled is None
            else enabled
        )
        label = self.preprocessing_method_var.get()
        method = PREPROCESSING_LABEL_TO_ID.get(label)
        if method is None:
            raise ValueError(f"unsupported preprocessing method: {label}")
        if not is_enabled:
            return make_preprocessing_config(False, method)

        values: dict[str, int | float] = {}
        for name, _label, _default, is_integer in PREPROCESSING_PARAMETERS.get(
            method, ()
        ):
            raw_value = self.preprocessing_parameter_vars[name].get().strip()
            try:
                value: int | float
                if is_integer:
                    value = int(raw_value)
                    if str(value) != raw_value:
                        raise ValueError
                else:
                    value = float(raw_value)
            except ValueError as error:
                kind = "integer" if is_integer else "number"
                raise ValueError(f"{name} must be a valid {kind}") from error
            values[name] = value
        return make_preprocessing_config(True, method, values)

    @staticmethod
    def _preprocessing_description(
        config: PreprocessingConfig,
        mode: PreprocessingMode | None = None,
    ) -> str:
        if mode == "off":
            return "OFF · mandatory preparation only"
        if mode == "automatic" and not config.enabled:
            return "AUTOMATIC · no optional operation recommended"
        if not config.enabled:
            return "MANUAL · no optional operation selected"
        if config.method == "none":
            return "MANUAL · no optional operation selected"
        values = ", ".join(
            f"{name}={value:g}" if isinstance(value, float) else f"{name}={value}"
            for name, value in config.parameters
        )
        label = PREPROCESSING_ID_TO_LABEL.get(
            config.method,
            config.method.replace("_", " ").title(),
        )
        prefix = "AUTOMATIC" if mode == "automatic" else "MANUAL"
        return f"{prefix} · {label} · {values}"

    def _update_preprocessing_control_state(self) -> None:
        manual = self.preprocessing_mode_var.get() == "MANUAL"
        state = "normal" if manual else "disabled"
        self.preprocessing_method_menu.configure(state=state)
        for entry in self.preprocessing_parameter_entries:
            entry.configure(state=state)

    def _on_preprocessing_mode_change(self, mode: str) -> None:
        if mode not in ("OFF", "MANUAL", "AUTOMATIC"):
            self.status_var.set(f"Unsupported preprocessing mode: {mode}")
            return
        self.preprocessing_mode_var.set(mode)
        self._update_preprocessing_control_state()
        self._invalidate_results()
        self._refresh_preprocessing_preview()
        self._update_action_states()
        self.status_var.set(
            f"Preprocessing mode changed to {mode}. Run processing to refresh results."
        )

    def _on_preprocessing_configuration_changed(
        self, _event: object = None
    ) -> None:
        if self._current_preprocessing_mode() != "manual":
            return
        self._invalidate_results()
        try:
            config = self._current_preprocessing_config()
        except (TypeError, ValueError) as error:
            self.status_var.set(f"Invalid preprocessing settings: {error}")
            if self.current_page == "processing":
                self._refresh_preprocessing_preview(
                    preprocessing=PreprocessingConfig(),
                    mode="off",
                )
                if "preprocessed" in self.result_panels:
                    self.result_panels["preprocessed"].show_empty_state(
                        f"Invalid preprocessing settings: {error}"
                    )
                self._update_action_states()
            return
        if self.current_page == "processing":
            self._refresh_preprocessing_preview(
                preprocessing=config,
                mode="manual",
            )
        if config.enabled and config.method != "none":
            self.status_var.set(
                f"Preprocessing configured · {self._preprocessing_description(config)}"
            )
        else:
            self.status_var.set("Manual preprocessing is set to None.")
        self._update_action_states()

    def _refresh_preprocessing_preview(
        self,
        *,
        preprocessing: PreprocessingConfig | None = None,
        mode: PreprocessingMode | None = None,
    ) -> None:
        if self.selected_image is None:
            if "original" in self.result_panels:
                self.result_panels["original"].show_empty_state(
                    "Select an image to preview the source."
                )
            if "preprocessed" in self.result_panels:
                self.result_panels["preprocessed"].show_empty_state(
                    "The FFT input will appear after selecting an image."
                )
            self.preview_preprocessing_selection = None
            if self.preprocessing_analysis_label is not None:
                self.preprocessing_analysis_label.configure(
                    text="Select an image to analyze its conditions."
                )
            return
        try:
            selected_mode = mode or self._current_preprocessing_mode()
            config = (
                self._current_preprocessing_config(enabled=True)
                if preprocessing is None and selected_mode == "manual"
                else PreprocessingConfig()
                if preprocessing is None
                else preprocessing
            )
            original, processed, source_size, selection = prepare_image_details(
                self.selected_image,
                config,
                preprocessing_mode=selected_mode,
            )
        except (OSError, TypeError, ValueError, cv2.error) as error:
            LOGGER.exception("Could not prepare preprocessing preview")
            try:
                original, _, source_size, _ = prepare_image_preview(
                    self.selected_image
                )
                width, height = source_size
                detail = (
                    f"{self.selected_image_path.name} · {width} × {height} px"
                    if self.selected_image_path is not None
                    else f"{width} × {height} px"
                )
                if "original" in self.result_panels:
                    self.result_panels["original"].show_array(
                        original, detail=detail
                    )
            except (OSError, TypeError, ValueError, cv2.error):
                LOGGER.exception("Could not prepare grayscale source preview")
            if "preprocessed" in self.result_panels:
                self.result_panels["preprocessed"].show_empty_state(
                    f"Preprocessing unavailable: {error}"
                )
            self.preview_preprocessing_selection = None
            if self.preprocessing_analysis_label is not None:
                self.preprocessing_analysis_label.configure(
                    text=f"Image analysis unavailable: {error}"
                )
            return

        self.preview_preprocessing_selection = selection
        analysis = selection.analysis
        recommendation = selection.recommendation
        recommended_label = PREPROCESSING_ID_TO_LABEL.get(
            recommendation.method,
            recommendation.method,
        )
        recommended_parameters = ", ".join(
            f"{name}={value:g}" if isinstance(value, float) else f"{name}={value}"
            for name, value in recommendation.parameters
        )
        applied_description = self._preprocessing_description(
            selection.applied_config,
            selection.mode,
        )
        if self.preprocessing_analysis_label is not None:
            self.preprocessing_analysis_label.configure(
                text=(
                    "Detected: "
                    + ", ".join(analysis.conditions)
                    + "\n"
                    + (
                        f"Mean {analysis.mean_brightness:.1f} · "
                        f"contrast σ {analysis.contrast_standard_deviation:.1f} · "
                        f"noise {analysis.noise_estimate:.1f} · "
                        f"impulses {analysis.salt_pepper_percent:.2f}%"
                    )
                    + f"\nRecommended: {recommended_label}"
                    + (
                        f" · {recommended_parameters}"
                        if recommended_parameters
                        else ""
                    )
                    + f"\n{recommendation.explanation}"
                    + f"\nApplied: {applied_description}"
                )
            )
        width, height = source_size
        filename = (
            self.selected_image_path.name
            if self.selected_image_path is not None
            else ""
        )
        detail = f"{filename} · {width} × {height} px"
        if "original" in self.result_panels:
            self.result_panels["original"].show_array(original, detail=detail)
        if "preprocessed" in self.result_panels:
            self.result_panels["preprocessed"].show_array(
                processed,
                detail=applied_description,
            )
        if "original" in self.comparison_panels:
            self.comparison_panels["original"].show_array(original, detail=detail)

    def _build_content(self) -> None:
        content = ctk.CTkFrame(self.root, fg_color=PAGE_BACKGROUND, corner_radius=0)
        content.grid(row=0, column=1, sticky="nsew")
        content.grid_columnconfigure(0, weight=1)
        content.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(content, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=30, pady=(22, 12))
        header.grid_columnconfigure(0, weight=1)
        self.page_title = ctk.CTkLabel(
            header,
            text="Image Processing",
            text_color=TEXT,
            font=ctk.CTkFont(size=23, weight="bold"),
            anchor="w",
        )
        self.page_title.grid(row=0, column=0, sticky="w")
        self.page_subtitle = ctk.CTkLabel(
            header,
            text="Frequency-domain edge detection workspace",
            text_color=MUTED,
            font=ctk.CTkFont(size=12),
            anchor="w",
        )
        self.page_subtitle.grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.stage_badge = ctk.CTkLabel(
            header,
            text="GAUSSIAN · BUTTERWORTH · OTSU",
            width=145,
            height=30,
            fg_color="#202c31",
            text_color=ACCENT,
            corner_radius=12,
            font=ctk.CTkFont(size=10, weight="bold"),
        )
        self.stage_badge.grid(row=0, column=1, rowspan=2, sticky="e")
        action_bar = ctk.CTkFrame(header, fg_color="transparent")
        action_bar.grid(row=2, column=0, columnspan=2, sticky="e", pady=(12, 0))
        self.preprocessing_compare_button = ctk.CTkButton(
            action_bar,
            text="Compare Preprocessing",
            width=180,
            height=32,
            fg_color="#203b39",
            hover_color="#28544e",
            border_color="#31665e",
            border_width=1,
            text_color="#c9f0e9",
            command=self._run_preprocessing_comparison,
            state="disabled",
        )
        self.preprocessing_compare_button.pack(side="left", padx=(0, 8))
        self.save_results_button = ctk.CTkButton(
            action_bar,
            text="Save Results · PNG",
            width=145,
            height=32,
            fg_color="#232731",
            hover_color="#2b303b",
            border_color=BORDER,
            border_width=1,
            text_color=TEXT,
            command=self._save_results,
            state="disabled",
        )
        self.save_results_button.pack(side="left", padx=(0, 8))
        self.export_csv_button = ctk.CTkButton(
            action_bar,
            text="Export Statistics · CSV",
            width=175,
            height=32,
            fg_color="#232731",
            hover_color="#2b303b",
            border_color=BORDER,
            border_width=1,
            text_color=TEXT,
            command=self._export_csv,
            state="disabled",
        )
        self.export_csv_button.pack(side="left", padx=(0, 8))
        self.run_experiments_button = ctk.CTkButton(
            action_bar,
            text="Run Dataset Experiments",
            width=190,
            height=32,
            fg_color="#232731",
            hover_color="#2b303b",
            border_color=BORDER,
            border_width=1,
            text_color=TEXT,
            command=self._run_dataset_experiments,
        )
        self.run_experiments_button.pack(side="left")

        self.page_container = ctk.CTkScrollableFrame(
            content,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_button_color="#333945",
            scrollbar_button_hover_color="#49515f",
        )
        self.page_container.grid(row=1, column=0, sticky="nsew", padx=22, pady=(0, 5))
        self.page_container.grid_columnconfigure(0, weight=1)
        status_bar = ctk.CTkFrame(
            content,
            fg_color="#171a21",
            height=35,
            corner_radius=0,
        )
        status_bar.grid(row=2, column=0, sticky="ew")
        status_bar.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            status_bar,
            textvariable=self.status_var,
            text_color="#aab1bd",
            font=ctk.CTkFont(size=11),
            anchor="w",
        ).grid(row=0, column=0, sticky="ew", padx=22, pady=8)
        self.experiment_progress = ctk.CTkProgressBar(
            status_bar,
            width=140,
            height=8,
            mode="indeterminate",
            progress_color=ACCENT,
            fg_color="#2b303b",
        )
        self.experiment_progress.grid(row=0, column=1, padx=14)
        self.experiment_progress.grid_remove()
        ctk.CTkLabel(
            status_bar,
            text="LOCAL FREQUENCY-DOMAIN PROCESSING",
            text_color="#818896",
            font=ctk.CTkFont(size=9, weight="bold"),
        ).grid(row=0, column=2, sticky="e", padx=22)

    def _show_page(self, page: str) -> None:
        self.current_page = page
        for child in self.page_container.winfo_children():
            child.destroy()
        self.original_panel = None
        self.result_panels.clear()
        self.comparison_panels.clear()
        self.statistics_values.clear()
        self.statistics_notes.clear()
        self.comparison_charts = None

        dataset_selected = page == "dataset"
        self.dataset_nav.configure(
            fg_color="#203b39" if dataset_selected else "transparent",
            text_color=ACCENT if dataset_selected else "#b7bdc8",
        )
        self.processing_nav.configure(
            fg_color="#203b39" if not dataset_selected else "transparent",
            text_color=ACCENT if not dataset_selected else "#b7bdc8",
        )
        if dataset_selected:
            self.page_title.configure(text="Dataset Explorer")
            self.page_subtitle.configure(
                text="Browse and select images from the local project dataset"
            )
            self._build_dataset_page()
        else:
            self.page_title.configure(text="Image Processing")
            self.page_subtitle.configure(
                text="Frequency-domain edge detection workspace"
            )
            self._build_processing_page()

    def _build_dataset_page(self) -> None:
        frame = self.page_container
        frame.grid_columnconfigure(0, weight=1)
        summary = ctk.CTkFrame(frame, fg_color=CARD, corner_radius=10)
        summary.grid(row=0, column=0, sticky="ew", padx=3, pady=(3, 17))
        summary.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            summary,
            text=f"{self.snapshot.total_images} images discovered",
            text_color=TEXT,
            font=ctk.CTkFont(size=15, weight="bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=16, pady=(13, 2))
        ctk.CTkLabel(
            summary,
            text=(
                f"{len(CATEGORIES) - len(self.snapshot.missing_categories)} of "
                f"{len(CATEGORIES)} categories available · "
                f"{self.snapshot.root}"
            ),
            text_color=MUTED,
            font=ctk.CTkFont(size=11),
            anchor="w",
        ).grid(row=1, column=0, sticky="w", padx=16, pady=(0, 12))

        if self.snapshot.missing_categories:
            ctk.CTkLabel(
                frame,
                text=(
                    "Missing dataset folders: "
                    + ", ".join(self.snapshot.missing_categories)
                ),
                text_color="#e6bf77",
                font=ctk.CTkFont(size=11),
                anchor="w",
                wraplength=880,
            ).grid(row=1, column=0, sticky="ew", padx=5, pady=(0, 12))

        start_row = 2 if self.snapshot.missing_categories else 1
        self.thumbnail_cards.clear()
        self.thumbnail_images.clear()
        for category_index, category in enumerate(CATEGORIES):
            images = self.snapshot.images_by_category[category]
            row = start_row + category_index
            category_card = ctk.CTkFrame(
                frame,
                fg_color=CARD,
                corner_radius=10,
                border_color=BORDER,
                border_width=1,
            )
            category_card.grid(
                row=row, column=0, sticky="ew", padx=3, pady=(0, 14)
            )
            for column in range(3):
                category_card.grid_columnconfigure(column, weight=1)
            title = category.replace("_", " ").title()
            ctk.CTkLabel(
                category_card,
                text=title,
                text_color=TEXT,
                font=ctk.CTkFont(size=14, weight="bold"),
                anchor="w",
            ).grid(row=0, column=0, sticky="w", padx=14, pady=(12, 8))
            ctk.CTkLabel(
                category_card,
                text=f"{len(images)} images",
                text_color=MUTED,
                font=ctk.CTkFont(size=11),
            ).grid(row=0, column=2, sticky="e", padx=14, pady=(12, 8))

            for image_index, path in enumerate(images):
                self._create_thumbnail(category_card, path, image_index)

            if not images:
                ctk.CTkLabel(
                    category_card,
                    text="No supported image files found in this category.",
                    text_color=MUTED,
                    font=ctk.CTkFont(size=11),
                    anchor="w",
                ).grid(row=1, column=0, columnspan=3, sticky="ew", padx=14, pady=10)

        ctk.CTkLabel(
            frame,
            text="Select a thumbnail to preview it in the processing workspace.",
            text_color=MUTED,
            font=ctk.CTkFont(size=11),
            anchor="w",
        ).grid(row=start_row + len(CATEGORIES), column=0, sticky="w", padx=5, pady=2)

    def _create_thumbnail(
        self, parent: ctk.CTkFrame, path: Path, image_index: int
    ) -> None:
        row = image_index // 3 + 1
        column = image_index % 3
        is_selected = self.selected_image_path == path
        card = ctk.CTkFrame(
            parent,
            fg_color=SELECTED if is_selected else "#1c2028",
            border_color=ACCENT if is_selected else BORDER,
            border_width=2 if is_selected else 1,
            corner_radius=8,
        )
        card.grid(row=row, column=column, sticky="nsew", padx=8, pady=7)
        self.thumbnail_cards[path] = card
        try:
            image = load_rgb_image(path)
            preview = ImageOps.pad(
                image, (148, 92), color="#14171d", centering=(0.5, 0.5)
            )
            thumbnail = ctk.CTkImage(
                light_image=preview,
                dark_image=preview,
                size=(148, 92),
            )
            self.thumbnail_images.append(thumbnail)
            thumbnail_button = ctk.CTkButton(
                card,
                text="",
                image=thumbnail,
                width=148,
                height=92,
                fg_color="#14171d",
                hover_color="#252a33",
                corner_radius=6,
                command=lambda selected_path=path: self._select_dataset_image(
                    selected_path
                ),
            )
            thumbnail_button.grid(row=0, column=0, sticky="ew", padx=7, pady=(7, 5))
            filename = path.name
        except (OSError, ValueError, cv2.error) as error:
            ctk.CTkLabel(
                card,
                text="Preview unavailable",
                width=148,
                height=92,
                fg_color="#29232a",
                text_color="#d4a0a9",
                font=ctk.CTkFont(size=10),
                wraplength=130,
            ).grid(row=0, column=0, sticky="ew", padx=7, pady=(7, 5))
            filename = f"{path.name} · unreadable"
            self.status_var.set(f"Could not preview {path.name}: {error}")

        ctk.CTkLabel(
            card,
            text=filename,
            text_color=TEXT if not filename.endswith("unreadable") else "#d4a0a9",
            font=ctk.CTkFont(size=10, weight="bold"),
            anchor="w",
            wraplength=175,
        ).grid(row=1, column=0, sticky="ew", padx=9, pady=(1, 0))
        ctk.CTkLabel(
            card,
            text=path.parent.name.replace("_", " ").title(),
            text_color=MUTED,
            font=ctk.CTkFont(size=9),
            anchor="w",
        ).grid(row=2, column=0, sticky="ew", padx=9, pady=(0, 7))

    def _build_processing_page(self) -> None:
        frame = self.page_container
        for column in range(3):
            frame.grid_columnconfigure(column, weight=1, uniform="result_panels")
        ctk.CTkLabel(
            frame,
            text="FREQUENCY-DOMAIN WORKSPACE",
            text_color=MUTED,
            font=ctk.CTkFont(size=10, weight="bold"),
            anchor="w",
        ).grid(row=0, column=0, columnspan=3, sticky="w", padx=4, pady=(1, 9))

        panel_specs = (
            (
                "original",
                "Original Grayscale",
                "Select an image to preview its mandatory grayscale input.",
            ),
            (
                "preprocessed",
                "Preprocessed Grayscale · FFT Input",
                "Optional preprocessing output will appear here.",
            ),
            (
                "magnitude",
                "Fourier Magnitude Spectrum",
                "Run processing to calculate the input spectrum.",
            ),
            (
                "filtered_spectrum",
                "Filtered Frequency Spectrum",
                "The filtered spectrum will appear after processing.",
            ),
            (
                "response",
                "High-Pass Filter Response",
                "The filter response will appear after processing.",
            ),
            (
                "edges",
                "Final Binary Edge Image",
                "The Otsu edge image will appear after processing.",
            ),
        )
        self.result_empty_states = {
            key: empty_message for key, _, empty_message in panel_specs
        }
        for index, (key, title, empty_message) in enumerate(panel_specs):
            panel = ImagePanel(frame, title, empty_message)
            row, column = divmod(index, 3)
            panel.grid(
                row=row + 1,
                column=column,
                sticky="nsew",
                padx=4,
                pady=(0, 10),
            )
            self.result_panels[key] = panel
            if key == "original":
                self.original_panel = panel

        ctk.CTkLabel(
            frame,
            text="COMPARISON WORKSPACE",
            text_color=MUTED,
            font=ctk.CTkFont(size=10, weight="bold"),
            anchor="w",
        ).grid(row=3, column=0, columnspan=3, sticky="w", padx=4, pady=(9, 9))
        comparison_specs = (
            ("original", "Original", "Select an image to prepare a comparison."),
            ("gaussian_response", "Gaussian response", "Run Compare to populate."),
            (
                "butterworth_response",
                "Butterworth response",
                "Run Compare to populate.",
            ),
            (
                "gaussian_edges",
                "Gaussian binary edges",
                "Run Compare to populate.",
            ),
            (
                "butterworth_edges",
                "Butterworth binary edges",
                "Run Compare to populate.",
            ),
        )
        for index, (key, title, empty_message) in enumerate(comparison_specs):
            panel = ImagePanel(
                frame,
                title,
                empty_message,
                image_size=(2.8, 1.8),
            )
            row, column = divmod(index, 3)
            panel.grid(
                row=row + 4,
                column=column,
                sticky="nsew",
                padx=4,
                pady=(0, 10),
            )
            self.comparison_panels[key] = panel
        try:
            preview_config = self._current_preprocessing_config(
                enabled=True if self.showing_preprocessing_comparison else None
            )
        except (TypeError, ValueError):
            preview_config = PreprocessingConfig()
        self._refresh_preprocessing_preview(preprocessing=preview_config)
        next_row = self._build_statistics(frame, row=6)
        chart_title_row = next_row
        chart_row = chart_title_row + 1
        ctk.CTkLabel(
            frame,
            text=(
                "PREPROCESSING IMPACT"
                if self.showing_preprocessing_comparison
                else (
                    "METRIC COMPARISON"
                    if self.selected_algorithm == "Compare"
                    else "PROCESSING METRICS"
                )
            ),
            text_color=MUTED,
            font=ctk.CTkFont(size=10, weight="bold"),
            anchor="w",
        ).grid(
            row=chart_title_row,
            column=0,
            columnspan=3,
            sticky="w",
            padx=4,
            pady=(9, 9),
        )
        self.comparison_charts = ComparisonCharts(frame)
        self.comparison_charts.grid(
            row=chart_row,
            column=0,
            columnspan=3,
            sticky="ew",
            padx=4,
            pady=(0, 10),
        )
        if self.processing_output is not None:
            self._render_processing_output(self.processing_output)

    def _statistics_group_names(self) -> tuple[str, ...]:
        algorithms = (
            ("Gaussian", "Butterworth")
            if self.selected_algorithm == "Compare"
            else (self.selected_algorithm,)
        )
        if self.showing_preprocessing_comparison:
            return tuple(
                f"{state} · {algorithm}"
                for state in (
                    "OFF",
                    self.preprocessing_mode_var.get(),
                )
                for algorithm in algorithms
            )
        return tuple(algorithms)

    def _build_statistics(self, frame: ctk.CTkFrame, row: int) -> int:
        ctk.CTkLabel(
            frame,
            text="PROCESSING STATISTICS",
            text_color=MUTED,
            font=ctk.CTkFont(size=10, weight="bold"),
            anchor="w",
        ).grid(row=row, column=0, columnspan=3, sticky="w", padx=4, pady=(9, 9))
        labels = (
            ("processing_time_seconds", "Processing time"),
            ("edge_density_percent", "Edge density"),
            ("mean_absolute_response", "Mean absolute response"),
            ("response_standard_deviation", "Response standard deviation"),
            ("otsu_threshold", "Otsu threshold"),
        )
        groups = self._statistics_group_names()
        for algorithm_index, algorithm in enumerate(groups):
            stats = ctk.CTkFrame(
                frame,
                fg_color=CARD,
                corner_radius=10,
                border_color=BORDER,
                border_width=1,
            )
            stats.grid(
                row=row + 1 + algorithm_index,
                column=0,
                columnspan=3,
                sticky="ew",
                padx=4,
                pady=(0, 8),
            )
            stats.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(
                stats,
                text=f"{algorithm.upper()} STATISTICS",
                text_color=ACCENT,
                font=ctk.CTkFont(size=10, weight="bold"),
                anchor="w",
            ).grid(
                row=0,
                column=0,
                columnspan=len(labels),
                sticky="w",
                padx=14,
                pady=(10, 0),
            )
            self.statistics_values[algorithm] = {}
            self.statistics_notes[algorithm] = {}
            for column, (key, label) in enumerate(labels):
                stats.grid_columnconfigure(column, weight=1)
                cell = ctk.CTkFrame(stats, fg_color="transparent")
                cell.grid(row=1, column=column, sticky="ew", padx=12, pady=(6, 12))
                ctk.CTkLabel(
                    cell,
                    text=label,
                    text_color=MUTED,
                    font=ctk.CTkFont(size=10),
                    anchor="w",
                    wraplength=150,
                ).pack(anchor="w")
                value_label = ctk.CTkLabel(
                    cell,
                    text="—",
                    text_color="#cbd0d9",
                    font=ctk.CTkFont(size=19, weight="bold"),
                    anchor="w",
                )
                value_label.pack(anchor="w", pady=(4, 0))
                note_label = ctk.CTkLabel(
                    cell,
                    text="Will appear after processing",
                    text_color="#747b88",
                    font=ctk.CTkFont(size=9),
                    anchor="w",
                    wraplength=155,
                )
                note_label.pack(anchor="w")
                self.statistics_values[algorithm][key] = value_label
                self.statistics_notes[algorithm][key] = note_label
        return row + len(groups) + 1

    def _select_dataset_image(self, path: Path) -> None:
        try:
            image = load_rgb_image(path)
        except (OSError, ValueError, cv2.error) as error:
            self.status_var.set(f"Could not open {path.name}: {error}")
            return
        self._set_selected_image(path, image)

    def _choose_external_image(self) -> None:
        selected_path = filedialog.askopenfilename(
            parent=self.root,
            title="Choose an image",
            filetypes=SUPPORTED_FILE_TYPES,
        )
        if not selected_path:
            return
        path = Path(selected_path)
        try:
            image = load_rgb_image(path)
        except (OSError, ValueError, cv2.error) as error:
            self.status_var.set(f"Could not open {path.name}: {error}")
            return
        self._set_selected_image(path, image)

    def _set_selected_image(self, path: Path, image: Image.Image) -> None:
        self.selected_image_path = path
        self.selected_image = image
        height, width = image.height, image.width
        self._invalidate_results()
        self.status_var.set(f"Selected {path.name} · {width} × {height} px")
        if self.current_page == "dataset":
            self._show_page("processing")
        else:
            self._show_page(self.current_page)

    def _on_algorithm_change(self, algorithm: str) -> None:
        if algorithm == self.selected_algorithm:
            return
        if algorithm not in ("Gaussian", "Butterworth", "Compare"):
            self.status_var.set(f"Unsupported algorithm selection: {algorithm}")
            return
        self.selected_algorithm = cast(AlgorithmMode, algorithm)
        self._update_order_control_state()
        self._invalidate_results()
        if self.current_page == "processing":
            self._show_page("processing")
        self.status_var.set("Algorithm changed. Run processing to refresh results.")

    def _update_order_control_state(self) -> None:
        enabled = self.selected_algorithm != "Gaussian"
        state = "normal" if enabled else "disabled"
        self.order_slider.configure(state=state)
        self.order_entry.configure(state=state)

    def _on_cutoff_slider(self, value: float) -> None:
        new_radius = float(value)
        if new_radius != self.cutoff_radius:
            self.cutoff_radius = new_radius
            self._invalidate_results()
            self.status_var.set("Cutoff radius changed. Run processing to refresh results.")
        self.cutoff_text.set(f"{self.cutoff_radius:g}")

    def _commit_cutoff(self, _event: object = None) -> None:
        try:
            value = round(float(self.cutoff_text.get()), 1)
            if not math.isfinite(value) or not 1 <= value <= 256:
                raise ValueError
        except ValueError:
            self.cutoff_text.set(f"{self.cutoff_radius:g}")
            self.status_var.set("Cutoff radius R must be a number from 1 to 256.")
            return
        changed = value != self.cutoff_radius
        if changed:
            self._invalidate_results()
        self.cutoff_radius = value
        self.cutoff_slider.set(value)
        self.cutoff_text.set(f"{value:g}")
        if changed:
            self.status_var.set("Cutoff radius changed. Run processing to refresh results.")

    def _on_order_slider(self, value: float) -> None:
        new_order = int(round(value))
        if new_order != self.butterworth_order:
            self.butterworth_order = new_order
            self._invalidate_results()
            self.status_var.set("Butterworth order changed. Run processing to refresh results.")
        self.order_text.set(str(self.butterworth_order))

    def _commit_order(self, _event: object = None) -> None:
        value_text = self.order_text.get()
        try:
            value = int(value_text)
            if str(value) != value_text.strip() or not 1 <= value <= 10:
                raise ValueError
        except ValueError:
            self.order_text.set(str(self.butterworth_order))
            self.status_var.set("Butterworth order n must be an integer from 1 to 10.")
            return
        changed = value != self.butterworth_order
        if changed:
            self._invalidate_results()
        self.butterworth_order = value
        self.order_slider.set(value)
        self.order_text.set(str(value))
        if changed:
            self.status_var.set("Butterworth order changed. Run processing to refresh results.")

    def _run_processing(self) -> None:
        self._start_processing(preprocessing_comparison=False)

    def _run_preprocessing_comparison(self) -> None:
        self._start_processing(preprocessing_comparison=True)

    def _start_processing(self, *, preprocessing_comparison: bool) -> None:
        if self._experiment_running or self._export_in_progress:
            return
        if self.selected_image is None or self.selected_image_path is None:
            self.status_var.set("Choose a dataset or external image before processing.")
            return
        if self._active_run_id is not None:
            return
        try:
            preprocessing_mode = self._current_preprocessing_mode()
            preprocessing = (
                self._current_preprocessing_config(enabled=True)
                if preprocessing_mode == "manual"
                else PreprocessingConfig()
            )
            if preprocessing_comparison:
                if preprocessing_mode == "off":
                    raise ValueError(
                        "select MANUAL or AUTOMATIC mode before comparing"
                    )
                if preprocessing_mode == "manual" and (
                    not preprocessing.enabled or preprocessing.method == "none"
                ):
                    raise ValueError("select a manual preprocessing method to compare")
                if (
                    preprocessing_mode == "automatic"
                    and (
                        self.preview_preprocessing_selection is None
                        or not self.preview_preprocessing_selection.applied_config.enabled
                    )
                ):
                    raise ValueError(
                        "the automatic recommendation did not select a method"
                    )
        except (TypeError, ValueError) as error:
            self.status_var.set(f"Invalid preprocessing settings: {error}")
            return

        self._run_sequence += 1
        run_id = self._run_sequence
        self._active_run_id = run_id
        image = self.selected_image.copy()
        filename = self.selected_image_path.name
        category = (
            self.selected_image_path.parent.name
            if any(
                self.selected_image_path in paths
                for paths in self.snapshot.images_by_category.values()
            )
            else "external"
        )
        algorithm = self.selected_algorithm
        radius = self.cutoff_radius
        order = self.butterworth_order
        self.showing_preprocessing_comparison = preprocessing_comparison
        self.processing_output = None
        if self.current_page == "processing":
            self._show_page("processing")
        self.run_button.configure(state="disabled", text="Processing…")
        if preprocessing_comparison:
            self.status_var.set(
                f"Comparing preprocessing OFF/{preprocessing_mode.upper()} · "
                f"{algorithm} · please wait…"
            )
        else:
            self.status_var.set(f"Processing {algorithm} · please wait…")
        self._clear_processing_display()
        self._update_action_states()
        Thread(
            target=self._process_in_background,
            args=(
                run_id,
                image,
                filename,
                category,
                algorithm,
                radius,
                order,
                preprocessing,
                preprocessing_mode,
                preprocessing_comparison,
            ),
            daemon=True,
        ).start()

    def _process_in_background(
        self,
        run_id: int,
        image: Image.Image,
        filename: str,
        category: str,
        algorithm: AlgorithmMode,
        radius: float,
        order: int,
        preprocessing: PreprocessingConfig,
        preprocessing_mode: PreprocessingMode,
        preprocessing_comparison: bool,
    ) -> None:
        try:
            if preprocessing_comparison:
                output: ProcessingOutput = compare_preprocessing(
                    image,
                    filename,
                    category,
                    algorithm,
                    radius,
                    order,
                    preprocessing,
                    preprocessing_mode=preprocessing_mode,
                )
            else:
                output = process_image(
                    image,
                    filename,
                    category,
                    algorithm,
                    radius,
                    order,
                    preprocessing,
                    preprocessing_mode=preprocessing_mode,
                )
        except Exception as error:
            LOGGER.exception("Image processing failed for %s", filename)
            self.root.after(0, self._processing_failed, run_id, error)
            return
        self.root.after(0, self._processing_succeeded, run_id, output)

    def _processing_failed(self, run_id: int, error: Exception) -> None:
        if self._active_run_id != run_id:
            return
        self._active_run_id = None
        self.run_button.configure(state="normal", text="Run processing")
        self.status_var.set(f"Processing failed: {error}")
        self._clear_processing_display()
        self._update_action_states()

    def _processing_succeeded(
        self, run_id: int, output: ProcessingOutput
    ) -> None:
        if self._active_run_id != run_id:
            return
        self._active_run_id = None
        self.processing_output = output
        self.run_button.configure(state="normal", text="Run processing")
        self._render_processing_output(output)
        if isinstance(output, PreprocessingComparisonResult):
            algorithm_count = len(output.with_preprocessing.algorithm_results)
            self.status_var.set(
                "Preprocessing OFF/"
                f"{output.with_preprocessing.preprocessing_selection.mode.upper()} "
                "comparison complete · "
                f"{algorithm_count} algorithm(s) in each state"
            )
        else:
            self.status_var.set(
                f"Completed {output.algorithm_mode} processing · "
                f"{len(output.algorithm_results)} result(s)"
            )
        self._update_action_states()

    def _invalidate_results(self) -> None:
        self._run_sequence += 1
        self.processing_output = None
        if self._active_run_id is not None:
            self._active_run_id = None
            self.run_button.configure(state="normal", text="Run processing")
        self._clear_processing_display()
        self._update_action_states()

    def _clear_processing_display(self) -> None:
        if self.comparison_charts is not None:
            self.comparison_charts.show_empty_state()
        for key, panel in self.result_panels.items():
            if key not in ("original", "preprocessed"):
                panel.show_empty_state(self.result_empty_states[key])

        for key, panel in self.comparison_panels.items():
            if key != "original":
                panel.show_empty_state("Run processing to populate.")

        for values in self.statistics_values.values():
            for value_label in values.values():
                value_label.configure(text="—")
        for notes in self.statistics_notes.values():
            for note_label in notes.values():
                note_label.configure(text="Will appear after processing")

    def _render_processing_output(self, output: ProcessingOutput) -> None:
        if not self.result_panels:
            return
        filename = (
            self.selected_image_path.name
            if self.selected_image_path is not None
            else ""
        )
        if isinstance(output, PreprocessingComparisonResult):
            self._render_preprocessing_comparison(output, filename)
        else:
            width, height = output.source_size
            detail = f"{filename} · {width} × {height} px"
            self.result_panels["original"].show_array(
                output.original_grayscale_image,
                detail=detail,
            )
            self.result_panels["preprocessed"].show_array(
                output.preprocessed_grayscale_image,
                detail=self._preprocessing_description(
                    output.preprocessing_config,
                    output.preprocessing_selection.mode,
                ),
            )
            self.result_panels["magnitude"].show_array(output.magnitude_spectrum)
            self._render_algorithm_outputs(output.algorithm_results)
            if output.algorithm_mode == "Compare":
                result_by_algorithm = {
                    result.algorithm: result for result in output.algorithm_results
                }
                self._render_comparison_workspace(
                    output.grayscale_image,
                    result_by_algorithm,
                    state_label=None,
                )
            else:
                self.comparison_panels["original"].show_array(
                    output.grayscale_image
                )
                self._clear_algorithm_comparison_panels(
                    set(result.algorithm for result in output.algorithm_results)
                )
            self._render_statistics(output.algorithm_results)

    def _render_algorithm_outputs(
        self,
        results: tuple[AlgorithmProcessingResult, ...],
    ) -> None:
        if self.comparison_charts is not None:
            self.comparison_charts.show_results(
                results,
                labels=tuple(result.algorithm for result in results),
            )
        self.result_panels["filtered_spectrum"].show_arrays(
            tuple(
                (result.filtered_magnitude_spectrum, result.algorithm)
                for result in results
            )
        )
        self.result_panels["response"].show_arrays(
            tuple(
                (result.postprocessed.normalized_response, result.algorithm)
                for result in results
            )
        )
        self.result_panels["edges"].show_arrays(
            tuple(
                (result.postprocessed.edge_map, result.algorithm)
                for result in results
            )
        )

    def _render_preprocessing_comparison(
        self,
        output: PreprocessingComparisonResult,
        filename: str,
    ) -> None:
        off = output.without_preprocessing
        on = output.with_preprocessing
        width, height = off.source_size
        detail = f"{filename} · {width} × {height} px"
        self.result_panels["original"].show_array(
            off.original_grayscale_image,
            detail=detail,
        )
        self.result_panels["preprocessed"].show_array(
            on.preprocessed_grayscale_image,
            detail=self._preprocessing_description(
                output.preprocessing_config,
                on.preprocessing_selection.mode,
            ),
        )
        self.result_panels["magnitude"].show_arrays(
            (
                (off.magnitude_spectrum, "OFF"),
                (on.magnitude_spectrum, on.preprocessing_selection.mode.upper()),
            )
        )

        labeled_results = tuple(
            (state, result)
            for state, image_result in (
                ("OFF", off),
                (on.preprocessing_selection.mode.upper(), on),
            )
            for result in image_result.algorithm_results
        )
        if self.comparison_charts is not None:
            self.comparison_charts.show_results(
                tuple(result for _, result in labeled_results),
                labels=tuple(
                    f"{state} · {result.algorithm}"
                    for state, result in labeled_results
                ),
            )
        self.result_panels["filtered_spectrum"].show_arrays(
            tuple(
                (
                    result.filtered_magnitude_spectrum,
                    f"{state} · {result.algorithm}",
                )
                for state, result in labeled_results
            )
        )
        self.result_panels["response"].show_arrays(
            tuple(
                (
                    result.postprocessed.normalized_response,
                    f"{state} · {result.algorithm}",
                )
                for state, result in labeled_results
            )
        )
        self.result_panels["edges"].show_arrays(
            tuple(
                (
                    result.postprocessed.edge_map,
                    f"{state} · {result.algorithm}",
                )
                for state, result in labeled_results
            )
        )
        on_label = on.preprocessing_selection.mode.upper()
        self.comparison_panels["original"].show_arrays(
            (
                (off.grayscale_image, "OFF"),
                (on.grayscale_image, on_label),
            )
        )
        for algorithm in ("Gaussian", "Butterworth"):
            per_algorithm = {
                state: result
                for state, result in labeled_results
                if result.algorithm == algorithm
            }
            response_key = f"{algorithm.lower()}_response"
            edges_key = f"{algorithm.lower()}_edges"
            if per_algorithm:
                self.comparison_panels[response_key].show_arrays(
                    tuple(
                        (
                            result.postprocessed.normalized_response,
                            state,
                        )
                        for state, result in per_algorithm.items()
                    )
                )
                self.comparison_panels[edges_key].show_arrays(
                    tuple(
                        (result.postprocessed.edge_map, state)
                        for state, result in per_algorithm.items()
                    )
                )
            else:
                self.comparison_panels[response_key].show_empty_state(
                    f"{algorithm} was not selected for this run."
                )
                self.comparison_panels[edges_key].show_empty_state(
                    f"{algorithm} was not selected for this run."
                )
        self._render_statistics(
            tuple(result for _, result in labeled_results),
            labels=tuple(
                f"{state} · {result.algorithm}"
                for state, result in labeled_results
            ),
        )

    def _render_comparison_workspace(
        self,
        grayscale_image: np.ndarray,
        results_by_algorithm: dict[str, AlgorithmProcessingResult],
        *,
        state_label: str | None,
    ) -> None:
        self.comparison_panels["original"].show_array(grayscale_image)
        for algorithm in ("Gaussian", "Butterworth"):
            result = results_by_algorithm.get(algorithm)
            response_key = f"{algorithm.lower()}_response"
            edges_key = f"{algorithm.lower()}_edges"
            if result is None:
                self.comparison_panels[response_key].show_empty_state(
                    f"{algorithm} was not selected for this run."
                )
                self.comparison_panels[edges_key].show_empty_state(
                    f"{algorithm} was not selected for this run."
                )
                continue
            if state_label is None:
                self.comparison_panels[response_key].show_array(
                    result.postprocessed.normalized_response
                )
                self.comparison_panels[edges_key].show_array(
                    result.postprocessed.edge_map
                )
            else:
                self.comparison_panels[response_key].show_array(
                    result.postprocessed.normalized_response,
                    detail=state_label,
                )
                self.comparison_panels[edges_key].show_array(
                    result.postprocessed.edge_map,
                    detail=state_label,
                )

    def _clear_algorithm_comparison_panels(
        self, included_algorithms: set[str]
    ) -> None:
        for algorithm in ("Gaussian", "Butterworth"):
            if algorithm in included_algorithms:
                continue
            for suffix in ("response", "edges"):
                self.comparison_panels[
                    f"{algorithm.lower()}_{suffix}"
                ].show_empty_state(f"{algorithm} was not selected for this run.")

    def _render_statistics(
        self,
        results: Sequence[AlgorithmProcessingResult],
        *,
        labels: Sequence[str] | None = None,
    ) -> None:
        for index, result in enumerate(results):
            group = (
                labels[index]
                if labels is not None
                else result.algorithm
            )
            values = self.statistics_values.get(group)
            notes = self.statistics_notes.get(group)
            if values is None or notes is None:
                continue
            formatted = {
                "processing_time_seconds": (
                    f"{result.processing_time_seconds:.4f}",
                    "seconds · preprocessing excluded",
                ),
                "edge_density_percent": (
                    f"{result.edge_density_percent:.2f}",
                    "%",
                ),
                "mean_absolute_response": (
                    f"{result.mean_absolute_response:.4f}",
                    "intensity",
                ),
                "response_standard_deviation": (
                    f"{result.response_standard_deviation:.4f}",
                    "intensity",
                ),
                "otsu_threshold": (
                    f"{result.postprocessed.otsu_threshold:.2f}",
                    "uint8 threshold",
                ),
            }
            for key, (value, unit) in formatted.items():
                if key in values and key in notes:
                    values[key].configure(text=value)
                    notes[key].configure(text=unit)

    def _update_action_states(self) -> None:
        busy = (
            self._active_run_id is not None
            or self._experiment_running
            or self._export_in_progress
        )
        self.run_button.configure(
            state=(
                "normal"
                if self.selected_image is not None
                and not self._experiment_running
                and not self._export_in_progress
                and self._active_run_id is None
                else "disabled"
            )
        )
        selected_method = PREPROCESSING_LABEL_TO_ID.get(
            self.preprocessing_method_var.get()
        )
        mode = self.preprocessing_mode_var.get()
        can_compare_preprocessing = (
            mode == "MANUAL" and selected_method not in (None, "none")
        ) or (
            mode == "AUTOMATIC"
            and self.preview_preprocessing_selection is not None
            and self.preview_preprocessing_selection.applied_config.enabled
        )
        self.preprocessing_compare_button.configure(
            state=(
                "normal"
                if self.selected_image is not None
                and can_compare_preprocessing
                and not busy
                else "disabled"
            )
        )
        export_state = (
            "normal" if self.processing_output is not None and not busy else "disabled"
        )
        self.save_results_button.configure(state=export_state)
        self.export_csv_button.configure(state=export_state)
        self.run_experiments_button.configure(
            state="disabled" if busy else "normal"
        )
        self.reset_button.configure(
            state="disabled"
            if self._experiment_running or self._export_in_progress
            else "normal"
        )

    def _save_results(self) -> None:
        result = self.processing_output
        image_path = self.selected_image_path
        if (
            result is None
            or image_path is None
            or self._active_run_id is not None
            or self._experiment_running
            or self._export_in_progress
        ):
            return

        self._export_in_progress = True
        self._update_action_states()
        try:
            output_directory = filedialog.askdirectory(
                parent=self.root,
                title="Choose a folder for PNG results",
                mustexist=True,
            )
            if not output_directory:
                return
            try:
                paths = save_processing_images(
                    result,
                    image_path.name,
                    output_directory,
                )
            except FileExistsError as error:
                if not messagebox.askyesno(
                    "Replace existing PNG files?",
                    f"{error}\n\nReplace these files?",
                    parent=self.root,
                ):
                    self.status_var.set("PNG export cancelled; existing files were kept.")
                    return
                paths = save_processing_images(
                    result,
                    image_path.name,
                    output_directory,
                    overwrite=True,
                )
            self.status_var.set(f"Saved {len(paths)} PNG result images.")
            messagebox.showinfo(
                "PNG export complete",
                f"Saved {len(paths)} images to:\n{output_directory}",
                parent=self.root,
            )
        except (OSError, TypeError, ValueError) as error:
            LOGGER.exception("Could not save processing images")
            self.status_var.set(f"PNG export failed: {error}")
            messagebox.showerror(
                "PNG export failed",
                str(error),
                parent=self.root,
            )
        finally:
            self._export_in_progress = False
            self._update_action_states()

    def _export_csv(self) -> None:
        result = self.processing_output
        image_path = self.selected_image_path
        if (
            result is None
            or image_path is None
            or self._active_run_id is not None
            or self._experiment_running
            or self._export_in_progress
        ):
            return

        self._export_in_progress = True
        self._update_action_states()
        try:
            suggested_name = f"{image_path.stem}_processing_results.csv"
            output_path = filedialog.asksaveasfilename(
                parent=self.root,
                title="Export processing statistics",
                initialfile=suggested_name,
                defaultextension=".csv",
                filetypes=(("CSV files", "*.csv"),),
                confirmoverwrite=False,
            )
            if not output_path:
                return
            destination = Path(output_path)
            overwrite = False
            if destination.exists():
                overwrite = messagebox.askyesno(
                    "Replace existing CSV?",
                    f"{destination.name} already exists. Replace it?",
                    parent=self.root,
                )
                if not overwrite:
                    self.status_var.set("CSV export cancelled; existing file was kept.")
                    return
            saved_path = export_processing_csv(
                result,
                image_path.name,
                destination,
                overwrite=overwrite,
            )
            self.status_var.set(f"Exported statistics to {saved_path.name}.")
            messagebox.showinfo(
                "CSV export complete",
                f"Statistics exported to:\n{saved_path}",
                parent=self.root,
            )
        except (OSError, TypeError, ValueError) as error:
            LOGGER.exception("Could not export processing statistics")
            self.status_var.set(f"CSV export failed: {error}")
            messagebox.showerror(
                "CSV export failed",
                str(error),
                parent=self.root,
            )
        finally:
            self._export_in_progress = False
            self._update_action_states()

    @staticmethod
    def _next_experiment_output_directory() -> Path:
        base_directory = DEFAULT_OUTPUT_DIR / "gui_runs"
        run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        destination = base_directory / run_name
        suffix = 1
        while destination.exists():
            destination = base_directory / f"{run_name}_{suffix}"
            suffix += 1
        return destination

    def _run_dataset_experiments(self) -> None:
        if (
            self._active_run_id is not None
            or self._experiment_running
            or self._export_in_progress
        ):
            return
        if self.snapshot.total_images != 36 or self.snapshot.missing_categories:
            message = (
                "Dataset experiments require all 36 images in the six expected "
                "categories. Refresh the dataset and try again."
            )
            self.status_var.set(message)
            messagebox.showerror(
                "Dataset is incomplete",
                message,
                parent=self.root,
            )
            return
        try:
            preprocessing_mode = self._current_preprocessing_mode()
            preprocessing = (
                self._current_preprocessing_config(enabled=True)
                if preprocessing_mode == "manual"
                else PreprocessingConfig()
            )
            if (
                preprocessing_mode == "manual"
                and (not preprocessing.enabled or preprocessing.method == "none")
            ):
                raise ValueError("choose a method in MANUAL mode")
        except (TypeError, ValueError) as error:
            self.status_var.set(f"Invalid preprocessing settings: {error}")
            messagebox.showerror(
                "Invalid preprocessing settings",
                str(error),
                parent=self.root,
            )
            return
        output_directory = self._next_experiment_output_directory()
        state_count = 1 if preprocessing_mode == "off" else 2
        run_count = 36 * len(build_experiment_plan()) * state_count
        preprocessing_description = (
            self._preprocessing_description(preprocessing, preprocessing_mode)
        )
        if not messagebox.askyesno(
            "Run dataset experiments?",
            "This runs every filter configuration over the 36-image dataset "
            f"in {preprocessing_mode.upper()} mode"
            + (
                f" ({preprocessing_description})"
                if preprocessing_mode != "automatic"
                else " using a per-image heuristic recommendation"
            )
            + (
                " plus an OFF baseline"
                if state_count == 2
                else ""
            )
            + f", for {run_count} total runs. Existing experiment results will not be "
            "overwritten.\n\n"
            f"New results will be saved in:\n{output_directory}\n\nContinue?",
            parent=self.root,
        ):
            return
        try:
            output_directory.mkdir(parents=True, exist_ok=False)
        except OSError as error:
            self.status_var.set(f"Could not reserve experiment output folder: {error}")
            messagebox.showerror(
                "Could not start experiments",
                str(error),
                parent=self.root,
            )
            return

        self._experiment_running = True
        self.experiment_progress.grid()
        self.experiment_progress.start()
        self.status_var.set(
            f"Running dataset experiments · {self.snapshot.total_images} images · "
            f"{run_count} runs · {preprocessing_mode.upper()}…"
        )
        self._update_action_states()
        Thread(
            target=self._run_experiments_in_background,
            args=(output_directory, preprocessing, preprocessing_mode),
            daemon=True,
        ).start()

    def _run_experiments_in_background(
        self,
        output_directory: Path,
        preprocessing: PreprocessingConfig,
        preprocessing_mode: PreprocessingMode,
    ) -> None:
        try:
            if preprocessing_mode == "manual":
                report = run_all_experiments(
                    output_dir=output_directory,
                    preprocessing_configs=(PreprocessingConfig(), preprocessing),
                )
            else:
                report = run_all_experiments(
                    output_dir=output_directory,
                    preprocessing_mode=preprocessing_mode,
                )
        except Exception as error:
            LOGGER.exception("Dataset experiment run failed")
            self.root.after(
                0,
                self._experiments_failed,
                error,
                output_directory,
            )
            return
        self.root.after(0, self._experiments_succeeded, report)

    def _finish_experiments(self) -> None:
        self.experiment_progress.stop()
        self.experiment_progress.grid_remove()
        self._experiment_running = False
        self._update_action_states()

    def _experiments_failed(
        self, error: Exception, output_directory: Path
    ) -> None:
        self._finish_experiments()
        self.status_var.set(f"Dataset experiments failed: {error}")
        messagebox.showerror(
            "Dataset experiments failed",
            f"{error}\n\nAny partial outputs remain in:\n{output_directory}",
            parent=self.root,
        )

    def _experiments_succeeded(self, report: ExperimentReport) -> None:
        self._finish_experiments()
        self.status_var.set(
            f"Dataset experiments complete · {report.image_count} images · "
            f"{report.run_count} runs"
        )
        messagebox.showinfo(
            "Dataset experiments complete",
            f"Processed {report.image_count} images in {report.run_count} runs.\n\n"
            f"Metrics:\n{report.results_csv}\n\nSummary:\n{report.summary_csv}",
            parent=self.root,
        )

    def _reset(self) -> None:
        self._invalidate_results()
        self.showing_preprocessing_comparison = False
        self.selected_algorithm = "Gaussian"
        self.algorithm_selector.set(self.selected_algorithm)
        self._update_order_control_state()
        self.cutoff_radius = 60.0
        self.butterworth_order = 2
        self.cutoff_text.set("60")
        self.order_text.set("2")
        self.cutoff_slider.set(self.cutoff_radius)
        self.order_slider.set(self.butterworth_order)
        self.preprocessing_mode_var.set("OFF")
        self._update_preprocessing_control_state()
        self.preprocessing_method_var.set("None")
        self._rebuild_preprocessing_parameter_entries("none")
        self.selected_image_path = None
        self.selected_image = None
        self._update_action_states()
        self.status_var.set("Parameters and selected image reset.")
        if self.current_page == "dataset":
            self._show_page("dataset")
        elif self.current_page == "processing":
            self._show_page("processing")

    def run(self) -> None:
        self.root.mainloop()


def run() -> None:
    """Create and run the desktop application."""
    ImageEdgeDetectionApp().run()
