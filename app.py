from __future__ import annotations

import json
import os
import re
import sys
import uuid
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import keyring
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageOps
from psd_tools import PSDImage
from model_providers import (
    PROVIDER_OPTIONS,
    format_api_error,
    generate_image,
    infer_provider_type,
    model_catalog_url,
    provider_request_url,
)
from workbench_core import (
    APP_NAME,
    APP_ROOT,
    ASSET_PSD,
    EXPORT_DIR,
    KEYRING_SERVICE,
    PRINT_DPI,
    PRINT_HEIGHT,
    PRINT_WIDTH,
    PROJECT_DIR,
    SCENE_DIR,
    SCENE_NAMES,
    SETTINGS_PATH,
    USER_DIR,
    Artwork,
    ModelProfile,
    build_image_prompt,
    build_template_overlay,
    ensure_scenes,
    fit_print_canvas,
    fit_mockup_canvas,
    load_calibrations,
    load_json,
    model_profile_from_data,
    render_scene,
    resolve_direct_artwork_review,
    safe_name,
    save_json,
)
from PySide6.QtCore import QObject, QRunnable, QSignalBlocker, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QFont, QFontDatabase, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)


def image_to_pixmap(image: Image.Image) -> QPixmap:
    rgba = image.convert("RGBA")
    raw = rgba.tobytes("raw", "RGBA")
    qimage = QImage(raw, rgba.width, rgba.height, QImage.Format.Format_RGBA8888).copy()
    return QPixmap.fromImage(qimage)


class WorkerSignals(QObject):
    finished = Signal(object)
    failed = Signal(str)


class Worker(QRunnable):
    def __init__(self, task):
        super().__init__()
        self.task = task
        self.signals = WorkerSignals()

    @Slot()
    def run(self):
        try:
            self.signals.finished.emit(self.task())
        except Exception as exc:
            self.signals.failed.emit(str(exc))


def response_error(response: requests.Response) -> str:
    return format_api_error(response)


class ProfileDialog(QDialog):
    def __init__(self, profiles: list[ModelProfile], active_id: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("模型配置")
        self.setMinimumWidth(560)
        self.profiles = profiles
        layout = QVBoxLayout(self)
        self.list = QListWidget()
        self.profile_map: dict[int, ModelProfile] = {}
        for profile in profiles:
            item = QListWidgetItem(f"{profile.name}  ·  {profile.model}")
            item.setData(Qt.ItemDataRole.UserRole, profile.profile_id)
            self.list.addItem(item)
            if profile.profile_id == active_id:
                self.list.setCurrentItem(item)
        layout.addWidget(self.list)
        form = QFormLayout()
        self.name = QLineEdit()
        self.provider_type = QComboBox()
        for provider_type, option in PROVIDER_OPTIONS.items():
            self.provider_type.addItem(option["label"], provider_type)
        self.base_url = QLineEdit()
        self.model = QLineEdit()
        self.api_key = QLineEdit()
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
        form.addRow("配置名称", self.name)
        form.addRow("接口类型", self.provider_type)
        form.addRow("API 地址", self.base_url)
        form.addRow("模型 ID", self.model)
        form.addRow("API Key", self.api_key)
        layout.addLayout(form)
        self.provider_type.currentIndexChanged.connect(self.provider_type_changed)
        row = QHBoxLayout()
        self.save_profile = QPushButton("保存配置")
        self.test_profile = QPushButton("测试连通性")
        self.delete_profile = QPushButton("删除")
        row.addWidget(self.save_profile)
        row.addWidget(self.test_profile)
        row.addWidget(self.delete_profile)
        layout.addLayout(row)
        self.result = QLabel("连通性测试只访问模型目录，不会生成图片。图片生成请求使用所选接口类型对应的 TokenHub 路由。")
        self.result.setWordWrap(True)
        layout.addWidget(self.result)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)
        self.list.currentItemChanged.connect(self.load_selected)
        self.save_profile.clicked.connect(self.save_current)
        self.test_profile.clicked.connect(self.test_current)
        self.delete_profile.clicked.connect(self.delete_current)
        if self.list.count():
            self.load_selected(self.list.currentItem(), None)
        else:
            self.provider_type_changed(self.provider_type.currentIndex())

    def load_selected(self, current, _previous):
        if not current:
            self.name.clear()
            self.base_url.clear()
            self.model.clear()
            self.api_key.clear()
            self.provider_type_changed(self.provider_type.currentIndex())
            return
        profile_id = current.data(Qt.ItemDataRole.UserRole)
        profile = next(p for p in self.profiles if p.profile_id == profile_id)
        self.name.setText(profile.name)
        provider_type = profile.provider_type or infer_provider_type(profile.model, profile.base_url)
        self.provider_type.blockSignals(True)
        index = self.provider_type.findData(provider_type)
        self.provider_type.setCurrentIndex(index if index >= 0 else self.provider_type.findData("openai_images"))
        self.provider_type.blockSignals(False)
        self.base_url.setText(profile.base_url)
        self.model.setText(profile.model)
        self.api_key.setText(keyring.get_password(KEYRING_SERVICE, profile.profile_id) or "")

    def provider_type_changed(self, _index: int):
        provider_type = self.provider_type.currentData()
        option = PROVIDER_OPTIONS.get(provider_type)
        if not option:
            return
        current_base = self.base_url.text().strip()
        known_defaults = {value["base_url"] for value in PROVIDER_OPTIONS.values()}
        if not current_base or current_base in known_defaults:
            self.base_url.setText(option["base_url"])
        self.model.setText(option["model"])

    def save_current(self):
        name = self.name.text().strip()
        base_url = self.base_url.text().strip().rstrip("/")
        model = self.model.text().strip()
        provider_type = self.provider_type.currentData() or "openai_images"
        if not name or not base_url or not model:
            self.result.setText("请填写配置名称、API 地址和模型名称。")
            return
        item = self.list.currentItem()
        profile_id = item.data(Qt.ItemDataRole.UserRole) if item else uuid.uuid4().hex
        profile = ModelProfile(profile_id, name, base_url, model, provider_type)
        api_key = self.api_key.text().strip()
        if api_key:
            try:
                keyring.set_password(KEYRING_SERVICE, profile_id, api_key)
            except keyring.errors.KeyringError as exc:
                self.result.setText(f"保存 API Key 失败：{exc}")
                return
        existing = next((i for i, p in enumerate(self.profiles) if p.profile_id == profile_id), None)
        if existing is None:
            self.profiles.append(profile)
        else:
            self.profiles[existing] = profile
        if item:
            item.setText(f"{name}  ·  {model}")
        else:
            new_item = QListWidgetItem(f"{name}  ·  {model}")
            new_item.setData(Qt.ItemDataRole.UserRole, profile_id)
            self.list.addItem(new_item)
            self.list.setCurrentItem(new_item)
        if api_key:
            self.result.setText("配置已保存。API Key 存储在 Windows 凭据管理器中。")
        else:
            self.result.setText("模型配置已保存。请在 API Key 栏输入密钥后再次保存，才能生成图片。")

    def delete_current(self):
        item = self.list.currentItem()
        if not item:
            return
        answer = QMessageBox.question(
            self,
            "删除模型配置",
            "确定删除这套模型配置及其本地 API Key 吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        profile_id = item.data(Qt.ItemDataRole.UserRole)
        self.profiles = [profile for profile in self.profiles if profile.profile_id != profile_id]
        try:
            keyring.delete_password(KEYRING_SERVICE, profile_id)
        except keyring.errors.PasswordDeleteError:
            pass
        self.list.takeItem(self.list.row(item))
        self.result.setText("配置已删除。")

    def test_current(self):
        base_url = self.base_url.text().strip().rstrip("/")
        if not base_url:
            self.result.setText("请先填写 API 地址。")
            return
        api_key = self.api_key.text().strip()
        if not api_key:
            self.result.setText("请先输入 API Key 并保存配置，再测试连通性。")
            return
        endpoint = model_catalog_url(base_url)
        headers = {"Authorization": f"Bearer {api_key}"}
        self.test_profile.setEnabled(False)
        self.result.setText("正在检查模型列表接口……")
        worker = Worker(lambda: requests.get(endpoint, headers=headers, timeout=15))
        worker.signals.finished.connect(self.test_finished)
        worker.signals.failed.connect(self.test_failed)
        QThreadPool.globalInstance().start(worker)

    def test_finished(self, response):
        self.test_profile.setEnabled(True)
        if 200 <= response.status_code < 300:
            try:
                payload = response.json()
                catalog = payload.get("data", [])
                match = next((item for item in catalog if item.get("id") == self.model.text().strip()), None)
            except (ValueError, AttributeError):
                match = None
            if match:
                model_status = match.get("status", "unknown")
                self.result.setText(f"接口连接成功，模型目录状态为 {model_status}。此测试没有生成图片。")
            else:
                self.result.setText(f"API 地址和密钥可访问模型目录，HTTP {response.status_code}，但目录中未找到当前模型 ID。未发送图片生成请求。")
        elif response.status_code in (404, 405, 501):
            self.result.setText(f"服务可访问，但未提供兼容的模型列表接口（HTTP {response.status_code}）。")
        else:
            self.result.setText(f"连接失败，HTTP {response.status_code}：{response.text[:240]}")

    def test_failed(self, error: str):
        self.test_profile.setEnabled(True)
        self.result.setText(f"连接失败：{error}")


class SceneViewer(QDialog):
    def __init__(self, pixmap: QPixmap, title: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(900, 900)
        layout = QVBoxLayout(self)
        image = QLabel()
        image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        image.setPixmap(pixmap.scaled(860, 820, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        layout.addWidget(image)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("印物工作台 · 天眼阶梯")
        self.resize(1580, 980)
        self.thread_pool = QThreadPool.globalInstance()
        self.settings = load_json(SETTINGS_PATH, {"profiles": [], "active_profile": ""})
        self.profiles = []
        migrated_profiles = False
        for value in self.settings.get("profiles", []):
            if not value.get("provider_type"):
                migrated_profiles = True
            self.profiles.append(model_profile_from_data(value))
        if migrated_profiles:
            self.settings["profiles"] = [asdict(profile) for profile in self.profiles]
            save_json(SETTINGS_PATH, self.settings)
        self.artworks: list[Artwork] = []
        self.selected_artwork: Artwork | None = None
        self.scene_paths: list[Path] = []
        self.scene_calibrations = load_calibrations()
        self.preview_pixmaps: list[QPixmap] = []
        self.scene_base_pixmaps: list[QPixmap] = []
        self.template_overlay_cache: QPixmap | None = None
        self.draft_timer = QTimer(self)
        self.draft_timer.setSingleShot(True)
        self.draft_timer.setInterval(600)
        self.draft_timer.timeout.connect(self._save_draft)
        self._build_ui()
        self._load_artworks()
        self._load_scenes()
        self._restore_draft()
        self._set_theme()

    def closeEvent(self, event):
        self.draft_timer.stop()
        self._save_draft()
        super().closeEvent(event)

    def _build_ui(self):
        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.setCentralWidget(root)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(248)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(18, 22, 18, 18)
        brand = QLabel("印物工作台")
        brand.setObjectName("brand")
        side_layout.addWidget(brand)
        sub = QLabel("天眼阶梯 · iPhone 17 Pro Max")
        sub.setObjectName("muted")
        side_layout.addWidget(sub)
        self.new_button = QPushButton("＋  新建作品")
        self.new_button.setObjectName("primary")
        side_layout.addWidget(self.new_button)
        side_layout.addSpacing(20)
        side_layout.addWidget(QLabel("导航"))
        self.nav_design = QPushButton("设计工作台")
        self.nav_design.setCheckable(True)
        self.nav_design.setChecked(True)
        self.nav_works = QPushButton("作品列表")
        self.nav_works.setCheckable(True)
        side_layout.addWidget(self.nav_design)
        side_layout.addWidget(self.nav_works)
        side_layout.addSpacing(14)
        side_layout.addWidget(QLabel("最近作品"))
        self.artwork_list = QListWidget()
        side_layout.addWidget(self.artwork_list, 1)
        self.models_button = QPushButton("⚙  模型配置")
        side_layout.addWidget(self.models_button)

        self.pages = QStackedWidget()
        self.design_page = self._build_design_page()
        self.works_page = self._build_works_page()
        self.pages.addWidget(self.design_page)
        self.pages.addWidget(self.works_page)
        layout.addWidget(sidebar)
        layout.addWidget(self.pages, 1)
        self.setStatusBar(QStatusBar())
        self.new_button.clicked.connect(self.new_artwork)
        self.models_button.clicked.connect(self.open_profiles)
        self.nav_design.clicked.connect(lambda: self.change_page(0))
        self.nav_works.clicked.connect(lambda: self.change_page(1))
        self.artwork_list.itemClicked.connect(self.open_artwork_item)

    def _build_design_page(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(22, 18, 22, 18)
        header = QHBoxLayout()
        title = QLabel("新建印花作品")
        title.setObjectName("pageTitle")
        header.addWidget(title)
        header.addStretch(1)
        self.profile_combo = QComboBox()
        self.profile_combo.setMinimumWidth(220)
        self.profile_combo.currentIndexChanged.connect(self.profile_changed)
        self.profile_button = QPushButton("管理模型")
        header.addWidget(QLabel("图像模型"))
        header.addWidget(self.profile_combo)
        header.addWidget(self.profile_button)
        outer.addLayout(header)
        self.profile_button.clicked.connect(self.open_profiles)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self._build_controls())
        split.addWidget(self._build_canvas_panel())
        split.addWidget(self._build_properties())
        split.setSizes([300, 620, 260])
        outer.addWidget(split, 1)
        self._refresh_profile_combo()
        return page

    def _build_controls(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 14, 8, 0)
        layout.addWidget(QLabel("圖案描述"))
        self.prompt = QPlainTextEdit()
        self.prompt.setPlaceholderText("描述主體、風格、構圖與细節，例如：黑金线稿天眼阶梯，莲花纹样，中心对称，边缘留白……")
        self.prompt.setMinimumHeight(155)
        layout.addWidget(self.prompt)
        form = QFormLayout()
        self.style_combo = QComboBox()
        self.style_combo.addItems(["细腻纹理", "平面插画", "几何图形", "字体排版", "写实摄影", "水彩绘画"])
        self.placement_combo = QComboBox()
        self.placement_combo.addItems(["满版", "局部构图"])
        self.product_combo = QComboBox()
        self.product_combo.addItem("UV Apple iPhone 17 Pro Max · 天眼阶梯")
        form.addRow("绘画方式", self.style_combo)
        form.addRow("构图区域", self.placement_combo)
        form.addRow("配色方式", QLabel("按提示词、元素和氛围自动搭配"))
        form.addRow("厂家模板", self.product_combo)
        layout.addLayout(form)
        self.prompt.textChanged.connect(self._schedule_draft_save)
        self.style_combo.currentTextChanged.connect(self._schedule_draft_save)
        self.placement_combo.currentTextChanged.connect(self._schedule_draft_save)
        self.generate_button = QPushButton("生成印花图案")
        self.generate_button.setObjectName("primary")
        self.generate_button.clicked.connect(self.generate_artwork)
        layout.addWidget(self.generate_button)
        self.reuse_button = QPushButton("用已保存图案重新生成 8 张预览")
        self.reuse_button.clicked.connect(self.render_previews)
        layout.addWidget(self.reuse_button)
        note = QLabel("构图参考画布为 1132 × 2264 px。主要主体上限为画布宽 70%、高 35%，应留在黄色安全线内并避开摄像头区。主图缩至 80% 居中，系统识别主体后仅延展背景，不会复制主体填边。安全线按厂家参考图估算。生产 TIFF 仍为 1618 × 3289 px / 500 DPI。")
        note.setObjectName("muted")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch(1)
        return panel

    def _build_canvas_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 14, 8, 0)
        header = QHBoxLayout()
        header.addWidget(QLabel("印刷画布"))
        header.addStretch(1)
        self.canvas_info = QLabel(f"{PRINT_WIDTH} × {PRINT_HEIGHT} px  ·  {PRINT_DPI} DPI")
        self.canvas_info.setObjectName("muted")
        header.addWidget(self.canvas_info)
        self.overlay_checkbox = QCheckBox("显示打印区与参考线")
        self.overlay_checkbox.setToolTip("紫色打印区与顶部安全线基于厂家参考图估算，仅供屏幕校对，不进入生图图案或导出文件。")
        self.overlay_checkbox.toggled.connect(self.refresh_canvas)
        header.addWidget(self.overlay_checkbox)
        layout.addLayout(header)
        self.canvas_preview = QLabel("尚未生成圖案")
        self.canvas_preview.setObjectName("canvas")
        self.canvas_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas_preview.setMinimumSize(340, 420)
        self.canvas_preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.canvas_preview, 1)
        self.scene_status = QLabel("正在读取原始 PSD 场景……")
        self.scene_status.setObjectName("muted")
        layout.addWidget(self.scene_status)
        self.preview_grid = QGridLayout()
        self.preview_grid.setSpacing(8)
        self.preview_cards: list[QLabel] = []
        for index in range(8):
            card = QLabel(f"場景 {index + 1:02d}")
            card.setObjectName("sceneCard")
            card.setAlignment(Qt.AlignmentFlag.AlignCenter)
            card.setMinimumHeight(82)
            card.setCursor(Qt.CursorShape.PointingHandCursor)
            card.setToolTip(f"{SCENE_NAMES[index]}\n点击放大预览，右键重新渲染此场景")
            card.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            card.mousePressEvent = lambda event, i=index: self.open_scene(i) if event.button() == Qt.MouseButton.LeftButton else None
            card.customContextMenuRequested.connect(lambda _position, i=index: self.render_one_scene(i))
            self.preview_cards.append(card)
            cell = QWidget()
            cell_layout = QVBoxLayout(cell)
            cell_layout.setContentsMargins(2, 2, 2, 2)
            cell_layout.setSpacing(2)
            name = QLabel(SCENE_NAMES[index])
            name.setAlignment(Qt.AlignmentFlag.AlignCenter)
            name.setStyleSheet("font-size: 11px; color: #52606d;")
            cell_layout.addWidget(card, 1)
            cell_layout.addWidget(name)
            self.preview_grid.addWidget(cell, index // 4, index % 4)
        layout.addLayout(self.preview_grid)
        self.export_button = QPushButton("导出生产图与 8 张商品图")
        self.export_button.setObjectName("primary")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_delivery)
        layout.addWidget(self.export_button)
        return panel

    def _build_properties(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 14, 0, 0)
        title = QLabel("作品属性")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)
        self.layer_name = QLabel("印花图案")
        self.layer_visibility = QCheckBox("图层可见")
        self.layer_visibility.setChecked(True)
        self.scale_spin = QSpinBox()
        self.scale_spin.setRange(10, 200)
        self.scale_spin.setSuffix(" %")
        self.scale_spin.setValue(100)
        self.rotation_spin = QSpinBox()
        self.rotation_spin.setRange(-180, 180)
        self.rotation_spin.setSuffix("°")
        self.opacity_spin = QSpinBox()
        self.opacity_spin.setRange(0, 100)
        self.opacity_spin.setSuffix(" %")
        self.x_spin = QSpinBox()
        self.x_spin.setRange(-1600, 1600)
        self.x_spin.setSuffix(" px")
        self.y_spin = QSpinBox()
        self.y_spin.setRange(-3200, 3200)
        self.y_spin.setSuffix(" px")
        form = QFormLayout()
        form.addRow("图层", self.layer_name)
        form.addRow("显示", self.layer_visibility)
        form.addRow("尺寸", self.scale_spin)
        form.addRow("旋转", self.rotation_spin)
        form.addRow("透明度", self.opacity_spin)
        form.addRow("水平位置", self.x_spin)
        form.addRow("垂直位置", self.y_spin)
        layout.addLayout(form)
        for control in self._artwork_transform_controls():
            if isinstance(control, QCheckBox):
                control.toggled.connect(self.update_artwork_transform)
            else:
                control.valueChanged.connect(self.update_artwork_transform)
        source_group = QGroupBox("模板来源")
        source_layout = QVBoxLayout(source_group)
        for line in ("UV TIFF  ·  1618 × 3289 px / 500 DPI", "存图框架  ·  1575 × 3150 px / 500 DPI", "PSD 商品图  ·  8 个原始场景"):
            label = QLabel(line)
            label.setWordWrap(True)
            source_layout.addWidget(label)
        layout.addWidget(source_group)
        layout.addStretch(1)
        return panel

    def _artwork_transform_controls(self):
        return self.layer_visibility, self.scale_spin, self.rotation_spin, self.opacity_spin, self.x_spin, self.y_spin

    def _build_works_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(26, 22, 26, 22)
        top = QHBoxLayout()
        title = QLabel("作品列表")
        title.setObjectName("pageTitle")
        top.addWidget(title)
        top.addStretch(1)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("搜索作品或提示词")
        self.search_edit.setMaximumWidth(300)
        top.addWidget(self.search_edit)
        layout.addLayout(top)
        self.works_grid = QGridLayout()
        self.works_grid.setSpacing(14)
        layout.addLayout(self.works_grid)
        self.search_edit.textChanged.connect(self.filter_works)
        layout.addStretch(1)
        return page

    def _set_theme(self):
        self.setStyleSheet("""
            QWidget { background: #f4f6f8; color: #18212b; font-family: 'Microsoft YaHei UI'; font-size: 13px; }
            #sidebar { background: #ffffff; border-right: 1px solid #dce2e8; }
            #brand { font-size: 19px; font-weight: 700; }
            #pageTitle { font-size: 21px; font-weight: 700; }
            #sectionTitle { font-size: 15px; font-weight: 650; }
            #muted { color: #687482; }
            QPushButton { background: #ffffff; border: 1px solid #d7dee6; border-radius: 5px; padding: 8px 11px; text-align: left; }
            QPushButton:hover { border-color: #587f73; background: #f7faf8; }
            QPushButton:checked { background: #e8f0ec; border-color: #749487; color: #23453b; }
            QPushButton#primary { background: #236d57; color: white; border: none; font-weight: 600; text-align: center; padding: 10px; }
            QPushButton#primary:hover { background: #1b5b48; }
            QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QListWidget { background: white; border: 1px solid #d7dee6; border-radius: 4px; padding: 7px; }
            QComboBox::drop-down { border: none; width: 24px; }
            #canvas { background-color: #e5e9ed; border: 1px solid #cdd5dd; border-radius: 5px; }
            #sceneCard { background: #e5e9ed; border: 1px solid #d4dbe1; border-radius: 4px; color: #6d7885; }
            QGroupBox { border: 1px solid #d7dee6; border-radius: 4px; margin-top: 12px; padding: 8px; font-weight: 600; }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
        """)

    def _load_scenes(self):
        try:
            self.scene_paths = ensure_scenes()
            if not self.scene_paths:
                self.scene_status.setText("未找到 PSD 场景资源，请从场景资源位置导入 PSD。")
                return
            images = [Image.open(path) for path in self.scene_paths]
            self.scene_status.setText(f"已读取 PSD 场景 {len(images)} 个，原始顺序保留。")
            for index, image in enumerate(images):
                pixmap = image_to_pixmap(image)
                self.preview_cards[index].setPixmap(pixmap.scaled(135, 102, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
                self.scene_base_pixmaps.append(pixmap)
        except Exception as exc:
            self.scene_status.setText(f"PSD 场景读取失败：{exc}")

    def _load_artworks(self):
        self.artworks.clear()
        self.artwork_list.clear()
        for file in sorted(PROJECT_DIR.glob("*/artwork.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                artwork = Artwork(**json.loads(file.read_text(encoding="utf-8")))
                if Path(artwork.image_path).exists():
                    self.artworks.append(artwork)
                    item = QListWidgetItem(artwork.title)
                    item.setData(Qt.ItemDataRole.UserRole, artwork.artwork_id)
                    self.artwork_list.addItem(item)
            except (OSError, TypeError, json.JSONDecodeError):
                continue
        self._refresh_works_grid()

    def _refresh_profile_combo(self):
        if not hasattr(self, "profile_combo"):
            return
        self.profile_combo.clear()
        for profile in self.profiles:
            provider_label = PROVIDER_OPTIONS.get(profile.provider_type, {}).get("label", profile.provider_type)
            self.profile_combo.addItem(f"{profile.name} · {profile.model} · {provider_label}", profile.profile_id)
        active = self.settings.get("active_profile", "")
        index = self.profile_combo.findData(active)
        if index >= 0:
            self.profile_combo.setCurrentIndex(index)
        self.profile_combo.setEnabled(bool(self.profiles))
        if not self.profiles:
            self.profile_combo.addItem("尚未配置模型")

    def profile_changed(self, _index: int):
        profile_id = self.profile_combo.currentData()
        if profile_id:
            self.settings["active_profile"] = profile_id
            save_json(SETTINGS_PATH, self.settings)

    def open_profiles(self):
        dialog = ProfileDialog(self.profiles, self.settings.get("active_profile", ""), self)
        dialog.exec()
        self.profiles = dialog.profiles
        self.settings["profiles"] = [asdict(profile) for profile in self.profiles]
        if self.profiles and not any(p.profile_id == self.settings.get("active_profile") for p in self.profiles):
            self.settings["active_profile"] = self.profiles[0].profile_id
        save_json(SETTINGS_PATH, self.settings)
        self._refresh_profile_combo()

    def change_page(self, index: int):
        self.pages.setCurrentIndex(index)
        self.nav_design.setChecked(index == 0)
        self.nav_works.setChecked(index == 1)
        if index == 1:
            self._refresh_works_grid()

    def new_artwork(self):
        self.selected_artwork = None
        self.preview_pixmaps.clear()
        self.prompt.clear()
        self.style_combo.setCurrentIndex(0)
        self.placement_combo.setCurrentIndex(0)
        self.canvas_preview.setPixmap(QPixmap())
        self.canvas_preview.setText("尚未生成圖案")
        self.scene_status.setText(f"已读取 PSD 场景 {len(self.scene_paths)} 个，等待印花图案。")
        for card in self.preview_cards:
            card.clear()
        self.generate_button.setEnabled(True)
        self.export_button.setEnabled(False)
        self.reuse_button.setEnabled(True)
        self.overlay_checkbox.setEnabled(True)
        self.canvas_info.setText(f"{PRINT_WIDTH} × {PRINT_HEIGHT} px  ·  {PRINT_DPI} DPI")
        for control in self._artwork_transform_controls():
            control.setEnabled(True)
        self._schedule_draft_save()
        self.change_page(0)

    def _schedule_draft_save(self, *_):
        self.draft_timer.start()

    def _save_draft(self):
        save_json(USER_DIR / "current_draft.json", {
            "prompt": self.prompt.toPlainText(),
            "style": self.style_combo.currentText(),
            "placement": self.placement_combo.currentText(),
            "artwork_id": self.selected_artwork.artwork_id if self.selected_artwork else "",
        })

    def _restore_draft(self):
        draft = load_json(USER_DIR / "current_draft.json", {})
        self.prompt.setPlainText(draft.get("prompt", ""))
        self.style_combo.setCurrentText(draft.get("style", self.style_combo.currentText()))
        self.placement_combo.setCurrentText(draft.get("placement", self.placement_combo.currentText()))
        artwork = next((item for item in self.artworks if item.artwork_id == draft.get("artwork_id")), None)
        if artwork:
            self._apply_artwork(artwork)
        self.draft_timer.stop()

    def generate_artwork(self):
        prompt = self.prompt.toPlainText().strip()
        profile_id = self.profile_combo.currentData()
        profile = next((profile for profile in self.profiles if profile.profile_id == profile_id), None)
        if not prompt:
            QMessageBox.information(self, "需要提示词", "先描述要生成的手机壳图案。")
            return
        if profile is None:
            QMessageBox.information(self, "需要模型配置", "请先配置 API 地址、模型名称和 API Key。")
            return
        try:
            api_key = keyring.get_password(KEYRING_SERVICE, profile.profile_id)
        except keyring.errors.KeyringError as exc:
            QMessageBox.critical(self, "系统凭据不可用", f"读取 API Key 失败：{exc}")
            return
        if not api_key:
            QMessageBox.information(self, "需要 API Key", "请在模型配置中填写 API Key。")
            return
        enriched = build_image_prompt(
            prompt,
            self.style_combo.currentText(),
            self.placement_combo.currentText(),
            profile.model,
        )
        self.generate_button.setEnabled(False)
        self.statusBar().showMessage("正在调用图像模型……")
        worker = Worker(lambda: generate_image(profile.provider_type, profile.base_url, profile.model, api_key, enriched))
        worker.signals.finished.connect(lambda image: self._generation_finished(image, prompt, profile))
        worker.signals.failed.connect(self._generation_failed)
        self.thread_pool.start(worker)

    def _generation_finished(self, image: Image.Image, prompt: str, profile: ModelProfile):
        artwork_id = uuid.uuid4().hex
        folder = PROJECT_DIR / artwork_id
        folder.mkdir(parents=True, exist_ok=True)
        image_path = folder / "artwork.png"
        image.save(image_path, format="PNG")
        artwork = Artwork(
            artwork_id=artwork_id,
            title=prompt[:36].replace("\n", " ") or "未命名作品",
            prompt=prompt,
            profile_id=profile.profile_id,
            model=profile.model,
            provider_type=profile.provider_type,
            template="UV Apple iPhone 17 Pro Max · 天眼阶梯",
            style=self.style_combo.currentText(),
            palette=[],
            placement=self.placement_combo.currentText(),
            created_at=datetime.now().isoformat(timespec="seconds"),
            image_path=str(image_path),
        )
        self.artworks.insert(0, artwork)
        self.selected_artwork = artwork
        save_json(folder / "artwork.json", asdict(artwork))
        self._apply_artwork(artwork)
        self._refresh_artwork_list()
        self.render_previews()
        self.generate_button.setEnabled(True)
        self.statusBar().showMessage("生成完成，作品已保存。", 5000)

    def _generation_failed(self, error: str):
        self.generate_button.setEnabled(True)
        self.statusBar().showMessage("模型调用失败，已有作品未受影响。", 7000)
        QMessageBox.warning(self, "图案生成失败", error)

    def _apply_artwork(self, artwork: Artwork):
        saved = load_json(PROJECT_DIR / artwork.artwork_id / "artwork.json", None)
        if isinstance(saved, dict):
            artwork = Artwork(**saved)
        self.selected_artwork = artwork
        direct = artwork.render_mode == "direct"
        composition_issue = self._composition_issue(artwork)
        self.preview_pixmaps.clear()
        for card in self.preview_cards:
            card.clear()
        self.export_button.setEnabled(False)
        self.reuse_button.setEnabled(not composition_issue)
        self.overlay_checkbox.setEnabled(not composition_issue)
        self.canvas_info.setText("原图预览" if composition_issue else f"{PRINT_WIDTH} × {PRINT_HEIGHT} px  ·  {PRINT_DPI} DPI")
        self.prompt.setPlainText(artwork.prompt)
        self.style_combo.setCurrentText(artwork.style)
        self.placement_combo.setCurrentText(artwork.placement)
        with ExitStack() as signal_blockers:
            for control in self._artwork_transform_controls():
                signal_blockers.enter_context(QSignalBlocker(control))
                control.setEnabled(not direct)
            self.layer_visibility.setChecked(direct or artwork.visible)
            self.scale_spin.setValue(100 if direct else artwork.scale)
            self.rotation_spin.setValue(0 if direct else artwork.rotation)
            self.opacity_spin.setValue(100 if direct else artwork.opacity)
            self.x_spin.setValue(0 if direct else artwork.x_offset)
            self.y_spin.setValue(0 if direct else artwork.y_offset)
        self.refresh_canvas()
        status = f"已载入作品：{artwork.title}。可重新渲染 8 张样品预览。"
        if direct:
            status = f"已载入作品：{artwork.title}。请用打印区参考线人工检查构图。"
        self.scene_status.setText(composition_issue or status)
        self._schedule_draft_save()

    @staticmethod
    def _composition_issue(artwork: Artwork) -> str:
        if artwork.render_mode == "direct":
            review = resolve_direct_artwork_review(artwork)
            if review.get("status") != "manual":
                return review.get("message") or "原图不适合整幅直出。"
        return ""

    def _sync_selected_artwork(self):
        artwork = self.selected_artwork
        if artwork:
            saved = load_json(PROJECT_DIR / artwork.artwork_id / "artwork.json", None)
            if isinstance(saved, dict) and (
                saved.get("render_mode", "legacy") != artwork.render_mode
                or saved.get("composition_check", {}) != artwork.composition_check
            ):
                self._apply_artwork(artwork)

    def _set_canvas_image(self, image: Image.Image, *, overlay: bool = True):
        pixmap = image_to_pixmap(image)
        if overlay and self.overlay_checkbox.isChecked():
            reference = self._reference_overlay()
            if reference is not None:
                pixmap = pixmap.scaled(reference.size(), Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
                painter = QPainter(pixmap)
                painter.setOpacity(0.92)
                painter.drawPixmap(0, 0, reference)
                painter.end()
        self.canvas_preview.setPixmap(pixmap.scaled(self.canvas_preview.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _reference_overlay(self) -> QPixmap | None:
        if self.template_overlay_cache is not None:
            return self.template_overlay_cache
        self.template_overlay_cache = image_to_pixmap(build_template_overlay())
        return self.template_overlay_cache

    def refresh_canvas(self, *_):
        if self.selected_artwork:
            artwork = self.selected_artwork
            original_only = bool(self._composition_issue(artwork))
            with Image.open(artwork.image_path) as image:
                canvas = ImageOps.exif_transpose(image) if original_only else fit_print_canvas(image, artwork)
                self._set_canvas_image(canvas, overlay=not original_only)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh_canvas()

    @staticmethod
    def _artwork_mockup_canvas(artwork: Artwork) -> Image.Image:
        with Image.open(artwork.image_path) as source:
            if artwork.render_mode == "direct":
                return fit_mockup_canvas(source, direct=True)
            return fit_mockup_canvas(fit_print_canvas(source, artwork))

    def render_previews(self):
        self._sync_selected_artwork()
        if not self.selected_artwork:
            QMessageBox.information(self, "没有已保存图案", "先生成或从作品列表选择一个图案。")
            return
        artwork = self.selected_artwork
        if self._composition_issue(artwork):
            return
        if len(self.scene_paths) != 8:
            QMessageBox.warning(self, "场景资源不可用", "PSD 必须读取为 8 张场景后才能生成商品图。")
            return
        if len(self.scene_calibrations) != 8:
            self.scene_status.setText("PSD 已读取 8 个场景，但 8 个印刷面透视/开孔标定尚未配置。请在场景标定文件中完成标定后再导出商品图。")
            QMessageBox.warning(self, "场景尚未标定", "已读取原始 8 个场景。印刷面四边形和保护遮罩还未标定，因此不会输出错误的透视合成图。")
            return
        mockup_art = self._artwork_mockup_canvas(artwork)
        self.export_button.setEnabled(False)
        self.statusBar().showMessage("正在渲染 8 张商品预览……")
        tasks = [(i, self.scene_paths[i], mockup_art.copy(), self.scene_calibrations[i]) for i in range(8)]
        worker = Worker(lambda: (artwork, [(i, render_scene(path, art, calibration)) for i, path, art, calibration in tasks]))
        worker.signals.finished.connect(self._previews_finished)
        worker.signals.failed.connect(lambda error: self._scene_render_failed(artwork, error))
        self.thread_pool.start(worker)

    def _previews_finished(self, result):
        artwork, results = result
        if artwork is not self.selected_artwork:
            return
        self.preview_pixmaps = [image_to_pixmap(image) for _, image in results]
        for index, pixmap in enumerate(self.preview_pixmaps):
            self.preview_cards[index].setPixmap(pixmap.scaled(135, 102, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        self.export_button.setEnabled(True)
        self.scene_status.setText("8 张样品图已完成渲染。请人工检查构图。" if artwork.render_mode == "direct" else "8 张样品图已完成渲染。")
        self.statusBar().showMessage("8 张样品图渲染完成。", 5000)

    def render_one_scene(self, index: int):
        self._sync_selected_artwork()
        if not self.selected_artwork or len(self.scene_paths) != 8 or len(self.scene_calibrations) != 8:
            return
        artwork = self.selected_artwork
        if self._composition_issue(artwork):
            return
        image = self._artwork_mockup_canvas(artwork)
        self.statusBar().showMessage(f"正在重新渲染场景 {index + 1:02d}……")
        worker = Worker(lambda: (artwork, index, render_scene(self.scene_paths[index], image, self.scene_calibrations[index])))
        worker.signals.finished.connect(self._single_preview_finished)
        worker.signals.failed.connect(lambda error: self._scene_render_failed(artwork, error))
        self.thread_pool.start(worker)

    def _single_preview_finished(self, result):
        artwork, index, image = result
        if artwork is not self.selected_artwork:
            return
        pixmap = image_to_pixmap(image)
        while len(self.preview_pixmaps) < 8:
            self.preview_pixmaps.append(QPixmap())
        self.preview_pixmaps[index] = pixmap
        self.preview_cards[index].setPixmap(pixmap.scaled(135, 102, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        self.export_button.setEnabled(len(self.preview_pixmaps) == 8 and not any(item.isNull() for item in self.preview_pixmaps))
        self.statusBar().showMessage(f"场景 {index + 1:02d} 已重新渲染。", 4000)

    def _scene_render_failed(self, artwork: Artwork, error: str):
        if artwork is not self.selected_artwork:
            return
        self.export_button.setEnabled(False)
        self.statusBar().showMessage("场景渲染失败。印刷稿仍可继续保存和导出。", 7000)
        QMessageBox.warning(self, "场景渲染失败", error)

    def open_scene(self, index: int):
        if self.selected_artwork and self._composition_issue(self.selected_artwork):
            return
        if index < len(self.preview_pixmaps) and not self.preview_pixmaps[index].isNull():
            pixmap = self.preview_pixmaps[index]
        elif index < len(self.scene_base_pixmaps):
            pixmap = self.scene_base_pixmaps[index]
        else:
            return
        SceneViewer(pixmap, SCENE_NAMES[index], self).exec()

    def update_artwork_transform(self, *_):
        if not self.selected_artwork or self.selected_artwork.render_mode == "direct":
            return
        artwork = self.selected_artwork
        path = PROJECT_DIR / artwork.artwork_id / "artwork.json"
        saved = load_json(path, None)
        if not isinstance(saved, dict):
            return
        if saved.get("render_mode") == "direct":
            self._apply_artwork(artwork)
            return
        artwork.visible = self.layer_visibility.isChecked()
        artwork.scale = self.scale_spin.value()
        artwork.rotation = self.rotation_spin.value()
        artwork.opacity = self.opacity_spin.value()
        artwork.x_offset = self.x_spin.value()
        artwork.y_offset = self.y_spin.value()
        saved.update(visible=artwork.visible, scale=artwork.scale, rotation=artwork.rotation,
                     opacity=artwork.opacity, x_offset=artwork.x_offset, y_offset=artwork.y_offset)
        save_json(path, saved)
        self.refresh_canvas()

    def _refresh_artwork_list(self):
        self.artwork_list.clear()
        for artwork in self.artworks:
            item = QListWidgetItem(artwork.title)
            item.setData(Qt.ItemDataRole.UserRole, artwork.artwork_id)
            self.artwork_list.addItem(item)
        self._refresh_works_grid()

    def open_artwork_item(self, item: QListWidgetItem):
        artwork_id = item.data(Qt.ItemDataRole.UserRole)
        artwork = next((value for value in self.artworks if value.artwork_id == artwork_id), None)
        if artwork:
            self._apply_artwork(artwork)
            self.change_page(0)

    def _refresh_works_grid(self):
        while self.works_grid.count():
            item = self.works_grid.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        query = self.search_edit.text().strip().lower() if hasattr(self, "search_edit") else ""
        visible = [artwork for artwork in self.artworks if not query or query in artwork.title.lower() or query in artwork.prompt.lower()]
        for index, artwork in enumerate(visible):
            card = QFrame()
            card.setStyleSheet("QFrame {background:#fff;border:1px solid #d8dee5;border-radius:5px;} QLabel {border:none;}")
            card_layout = QVBoxLayout(card)
            preview = QLabel()
            preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
            if Path(artwork.image_path).exists():
                image = Image.open(artwork.image_path).convert("RGBA")
                preview.setPixmap(image_to_pixmap(image).scaled(170, 240, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
            card_layout.addWidget(preview)
            label = QLabel(artwork.title)
            label.setWordWrap(True)
            card_layout.addWidget(label)
            description = QLabel(f"{artwork.model} · {artwork.created_at}")
            description.setObjectName("muted")
            card_layout.addWidget(description)
            buttons = QHBoxLayout()
            reuse = QPushButton("复用并生成预览")
            reuse.clicked.connect(lambda _checked=False, value=artwork: self.reuse_artwork(value))
            buttons.addWidget(reuse)
            card_layout.addLayout(buttons)
            self.works_grid.addWidget(card, index // 4, index % 4)

    def filter_works(self, _text: str):
        self._refresh_works_grid()

    def reuse_artwork(self, artwork: Artwork):
        self._apply_artwork(artwork)
        self.change_page(0)
        self.render_previews()

    def export_delivery(self):
        self._sync_selected_artwork()
        if not self.selected_artwork:
            QMessageBox.information(self, "没有已保存图案", "先选择或生成一个图案。")
            return
        if self._composition_issue(self.selected_artwork):
            return
        if len(self.preview_pixmaps) != 8:
            QMessageBox.information(self, "样品图尚未完成", "请先完成 8 张场景预览。")
            return
        if any(pixmap.isNull() for pixmap in self.preview_pixmaps):
            QMessageBox.warning(self, "样品图不完整", "请重新生成缺失场景的预览后再导出。")
            return
        product_id, ok = QInputDialogCompat.get_text(self)
        if not ok:
            return
        product_id = safe_name(product_id)
        export_folder = EXPORT_DIR / product_id
        export_folder.mkdir(parents=True, exist_ok=True)
        artwork = self.selected_artwork
        production = fit_print_canvas(Image.open(artwork.image_path), artwork)
        production.save(export_folder / f"{product_id}_print.tif", format="TIFF", dpi=(PRINT_DPI, PRINT_DPI), compression="tiff_lzw")
        production.save(export_folder / f"{product_id}_print_check.png", format="PNG")
        for index, pixmap in enumerate(self.preview_pixmaps, 1):
            pixmap.toImage().save(str(export_folder / f"{product_id}_scene_{index:02d}.jpg"), "JPG", 95)
        manifest = {
            "product_id": product_id,
            "artwork_id": artwork.artwork_id,
            "prompt": artwork.prompt,
            "model": artwork.model,
            "profile_id": artwork.profile_id,
            "model_config": asdict(next((profile for profile in self.profiles if profile.profile_id == artwork.profile_id), ModelProfile(artwork.profile_id, "", "", artwork.model))),
            "template": artwork.template,
            "production_canvas": {"width_px": PRINT_WIDTH, "height_px": PRINT_HEIGHT, "dpi": PRINT_DPI},
            "scene_source": ASSET_PSD.name,
            "scenes": [{"index": i, "name": SCENE_NAMES[i - 1], "calibration": self.scene_calibrations[i - 1]} for i in range(1, 9)],
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        save_json(export_folder / "delivery_manifest.json", manifest)
        QMessageBox.information(self, "导出完成", f"交付文件已保存到：\n{export_folder}")


class QInputDialogCompat:
    @staticmethod
    def get_text(parent):
        dialog = QDialog(parent)
        dialog.setWindowTitle("商品 ID")
        layout = QVBoxLayout(dialog)
        edit = QLineEdit()
        edit.setPlaceholderText("例如 CASE-001")
        layout.addWidget(QLabel("输入商品 ID，用于生产文件和商品图命名。"))
        layout.addWidget(edit)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        result = dialog.exec()
        return edit.text().strip() or "case", result == QDialog.DialogCode.Accepted


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
    if font_path.exists():
        QFontDatabase.addApplicationFont(str(font_path))
        app.setFont(QFont("Microsoft YaHei UI"))
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
