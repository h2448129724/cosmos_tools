"""One visual language for the workbench and every embedded workspace."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

_CHECK_ICON_URL = (Path(__file__).resolve().parent / "assets" / "check.svg").as_posix()


class StatusTone(StrEnum):
    NEUTRAL = "neutral"
    INFO = "info"
    RUNNING = "running"
    SUCCESS = "success"
    WARNING = "warning"
    DANGER = "danger"


@dataclass(frozen=True, slots=True)
class ThemeTokens:
    canvas: str = "#f4f5f7"
    surface: str = "#ffffff"
    surface_subtle: str = "#f8f9fa"
    surface_muted: str = "#edf0f3"
    border: str = "#d5d9de"
    border_strong: str = "#c1c7ce"
    border_weak: str = "#e6e9ed"
    text: str = "#1f2328"
    text_secondary: str = "#5f6770"
    text_weak: str = "#848d97"
    primary: str = "#2f6497"
    primary_hover: str = "#265582"
    primary_pressed: str = "#1f476d"
    primary_selected: str = "#dce8f4"
    primary_soft: str = "#edf4fa"
    hover: str = "#eaedf1"
    pressed: str = "#dfe3e8"
    success: str = "#2d6a46"
    success_bg: str = "#e6f2eb"
    warning: str = "#8a5d17"
    warning_bg: str = "#f9eedc"
    danger: str = "#b0362e"
    danger_hover: str = "#992d26"
    danger_pressed: str = "#81241e"
    danger_bg: str = "#f7e4e2"
    neutral: str = "#525a63"
    neutral_bg: str = "#eceff2"
    canvas_dark: str = "#171c24"
    canvas_dark_text: str = "#c4cdd8"


DEFAULT_TOKENS = ThemeTokens()


def _legacy_tokens(tokens: ThemeTokens) -> Mapping[str, str]:
    values = {
        "bg_page": tokens.surface,
        "bg_card": tokens.surface,
        "border_main": tokens.border,
        "border_weak": tokens.border_weak,
        "primary": tokens.primary,
        "text_main": tokens.text,
        "text_secondary": tokens.text_secondary,
        "text_weak": tokens.text_weak,
        "success": tokens.success,
        "warning": tokens.warning,
        "danger": tokens.danger,
        "success_bg": tokens.success_bg,
        "warning_bg": tokens.warning_bg,
        "danger_bg": tokens.danger_bg,
        "neutral_bg": tokens.neutral_bg,
        "neutral_text": tokens.neutral,
        "sidebar_selected": tokens.primary_selected,
        "sidebar_hover": tokens.hover,
        "overview_bg": tokens.surface_subtle,
    }
    return MappingProxyType(values)


LEGACY_TOKENS = _legacy_tokens(DEFAULT_TOKENS)


def token_values(tokens: ThemeTokens = DEFAULT_TOKENS) -> Mapping[str, str]:
    return MappingProxyType(asdict(tokens))


def tone_colors(
    tone: StatusTone | str,
    tokens: ThemeTokens = DEFAULT_TOKENS,
) -> tuple[str, str, str]:
    try:
        resolved = StatusTone(tone)
    except ValueError:
        resolved = StatusTone.NEUTRAL
    values = {
        StatusTone.NEUTRAL: (tokens.neutral, tokens.neutral_bg, tokens.border),
        StatusTone.INFO: (tokens.primary, tokens.primary_selected, "#c5d4e1"),
        StatusTone.RUNNING: (tokens.primary, "#e5edf4", "#c5d4e1"),
        StatusTone.SUCCESS: (tokens.success, tokens.success_bg, "#c8d8ce"),
        StatusTone.WARNING: (tokens.warning, tokens.warning_bg, "#e2cfac"),
        StatusTone.DANGER: (tokens.danger, tokens.danger_bg, "#dec0bd"),
    }
    return values[resolved]


def status_badge_stylesheet(
    tone: StatusTone | str,
    tokens: ThemeTokens = DEFAULT_TOKENS,
) -> str:
    foreground, background, border = tone_colors(tone, tokens)
    return (
        f"color:{foreground};background:{background};border:1px solid {border};"
        "border-radius:2px;padding:3px 7px;font-size:11px;font-weight:600;"
    )


def _foundation_stylesheet(tokens: ThemeTokens) -> str:
    return f"""
QWidget {{
    font-family: "Microsoft YaHei UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Segoe UI", sans-serif;
    font-size: 13px;
    color: {tokens.text};
}}
QToolTip {{
    color: {tokens.text};
    background: {tokens.surface};
    border: 1px solid {tokens.border_strong};
    border-radius: 3px;
    padding: 5px 8px;
}}
QPushButton {{
    min-height: 30px;
    padding: 2px 11px;
    background: {tokens.surface};
    border: 1px solid {tokens.border_strong};
    border-radius: 4px;
    color: {tokens.text};
    font-weight: 550;
}}
QPushButton:hover {{
    background: {tokens.hover};
    border-color: #a6aeb7;
}}
QPushButton:pressed {{
    background: {tokens.pressed};
    border-color: #97a0aa;
}}
QPushButton:checked {{
    background: {tokens.primary_selected};
    border-color: {tokens.primary};
    color: {tokens.primary_pressed};
}}
QPushButton:disabled {{
    background: {tokens.surface_subtle};
    color: {tokens.text_weak};
    border-color: {tokens.border_weak};
}}
QPushButton[buttonRole="secondary"] {{
    background: {tokens.surface};
    border: 1px solid {tokens.border_strong};
    color: {tokens.text};
}}
QPushButton[buttonRole="secondary"]:hover {{
    background: {tokens.hover};
    border-color: #a6aeb7;
}}
QPushButton[buttonRole="secondary"]:pressed {{
    background: {tokens.pressed};
}}
QPushButton[buttonRole="primary"], QPushButton[primary="true"] {{
    background: {tokens.primary};
    border-color: {tokens.primary};
    color: #ffffff;
    font-weight: 600;
}}
QPushButton[buttonRole="primary"]:hover, QPushButton[primary="true"]:hover {{
    background: {tokens.primary_hover};
    border-color: {tokens.primary_hover};
}}
QPushButton[buttonRole="primary"]:pressed, QPushButton[primary="true"]:pressed {{
    background: {tokens.primary_pressed};
    border-color: {tokens.primary_pressed};
}}
QPushButton[buttonRole="primary"]:disabled, QPushButton[primary="true"]:disabled {{
    background: #9eb4ca;
    border-color: #9eb4ca;
    color: #f3f6f9;
}}
QPushButton[buttonRole="danger"] {{
    background: {tokens.danger};
    border-color: {tokens.danger};
    color: #ffffff;
    font-weight: 600;
}}
QPushButton[buttonRole="danger"]:hover {{
    background: {tokens.danger_hover};
    border-color: {tokens.danger_hover};
}}
QPushButton[buttonRole="danger"]:pressed {{
    background: {tokens.danger_pressed};
    border-color: {tokens.danger_pressed};
}}
QPushButton[buttonRole="danger"]:disabled {{
    background: #d8a6a3;
    border-color: #d8a6a3;
    color: #fbf4f4;
}}
QPushButton[buttonRole="ghost"] {{
    background: transparent;
    border-color: transparent;
    color: {tokens.text_secondary};
}}
QPushButton[buttonRole="ghost"]:hover {{
    background: {tokens.hover};
    border-color: transparent;
    color: {tokens.text};
}}
QPushButton[buttonRole="ghost"]:pressed {{
    background: {tokens.pressed};
    color: {tokens.text};
}}
QPushButton[buttonRole="ghost"]:checked {{
    background: {tokens.primary_selected};
    color: {tokens.primary_pressed};
}}
QPushButton[buttonRole="ghost"]:disabled {{
    background: transparent;
    border-color: transparent;
    color: {tokens.text_weak};
}}
QPushButton[compact="true"] {{
    min-height: 25px;
    padding: 1px 8px;
    font-size: 11px;
}}
QToolButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 3px;
    padding: 3px 6px;
    color: {tokens.text};
    font-weight: 550;
}}
QToolButton:hover {{
    background: {tokens.hover};
    border-color: {tokens.border_weak};
}}
QToolButton:pressed {{
    background: {tokens.pressed};
}}
QToolButton:checked {{
    color: {tokens.text};
}}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QDateEdit, QTimeEdit {{
    min-height: 30px;
    padding: 1px 8px;
    background: {tokens.surface};
    border: 1px solid {tokens.border_strong};
    border-radius: 4px;
    selection-background-color: {tokens.primary};
    selection-color: #ffffff;
}}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QDateEdit:hover, QTimeEdit:hover {{
    border-color: #a6aeb7;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QDateEdit:focus, QTimeEdit:focus {{
    border: 1px solid {tokens.primary};
    background: {tokens.surface};
}}
QLineEdit:read-only {{
    background: {tokens.surface_subtle};
    color: {tokens.text_secondary};
}}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    background: {tokens.surface_subtle};
    color: {tokens.text_weak};
    border-color: {tokens.border_weak};
}}
QLineEdit[dragActive="true"] {{
    border: 1px dashed {tokens.primary};
    background: {tokens.primary_soft};
}}
QLineEdit[validationState="error"], QComboBox[validationState="error"] {{
    border-color: {tokens.danger};
    background: #fff9f9;
}}
QLineEdit[validationState="warning"], QComboBox[validationState="warning"] {{
    border-color: {tokens.warning};
}}
QLineEdit[validationState="success"], QComboBox[validationState="success"] {{
    border-color: {tokens.success};
}}
QComboBox::drop-down {{
    border: none;
    width: 22px;
}}
QComboBox QAbstractItemView {{
    background: {tokens.surface};
    border: 1px solid {tokens.border_strong};
    border-radius: 4px;
    padding: 3px;
    outline: none;
    selection-background-color: {tokens.primary_selected};
    selection-color: {tokens.text};
}}
QPlainTextEdit, QTextEdit {{
    background: {tokens.surface};
    border: 1px solid {tokens.border};
    border-radius: 3px;
    padding: 6px;
    selection-background-color: {tokens.primary};
    selection-color: #ffffff;
}}
QPlainTextEdit:focus, QTextEdit:focus {{
    border-color: {tokens.primary};
}}
QPlainTextEdit[uiRole="logViewer"], QTextEdit[uiRole="logViewer"], QTextEdit#logOutput {{
    background: {tokens.canvas_dark};
    color: #e2e8f0;
    border: 1px solid #2b3340;
    font-family: "Cascadia Mono", "SF Mono", "JetBrains Mono", "Consolas", monospace;
    font-size: 11px;
}}
QListWidget, QTreeWidget, QTableWidget, QTableView {{
    background: {tokens.surface};
    border: 1px solid {tokens.border};
    border-radius: 3px;
    outline: none;
    alternate-background-color: {tokens.surface_subtle};
    gridline-color: {tokens.border_weak};
}}
QListWidget::item, QTreeWidget::item {{
    padding: 5px 8px;
    border-radius: 2px;
}}
QListWidget::item:hover, QTreeWidget::item:hover {{
    background: {tokens.hover};
}}
QListWidget::item:selected, QTreeWidget::item:selected, QTableWidget::item:selected, QTableView::item:selected {{
    background: {tokens.primary_selected};
    color: {tokens.text};
}}
QHeaderView::section {{
    background: {tokens.surface_muted};
    border: none;
    border-right: 1px solid {tokens.border_weak};
    border-bottom: 1px solid {tokens.border};
    padding: 6px 8px;
    color: {tokens.text_secondary};
    font-weight: 600;
}}
QGroupBox {{
    background: {tokens.surface};
    border: 1px solid {tokens.border};
    border-radius: 4px;
    margin-top: 10px;
    padding-top: 8px;
    font-weight: 600;
}}
QGroupBox::title {{
    left: 10px;
    padding: 0 6px;
    color: {tokens.text_secondary};
}}
QCheckBox, QRadioButton {{
    color: {tokens.text};
    spacing: 7px;
    background: transparent;
}}
QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 3px;
}}
QCheckBox::indicator:unchecked {{
    background: #ffffff;
    border: 1px solid #8a939d;
}}
QCheckBox::indicator:unchecked:hover {{
    border: 1px solid {tokens.primary};
    background: {tokens.primary_soft};
}}
QCheckBox::indicator:checked {{
    background: {tokens.primary};
    border: 1px solid {tokens.primary_hover};
    image: url("{_CHECK_ICON_URL}");
}}
QCheckBox::indicator:checked:hover {{
    background: {tokens.primary_hover};
    border: 1px solid {tokens.primary_pressed};
    image: url("{_CHECK_ICON_URL}");
}}
QCheckBox::indicator:disabled {{
    background: #d7dadd;
    border: 1px solid {tokens.text_weak};
}}
QCheckBox::indicator:checked:disabled {{
    background: #9eb4ca;
    border: 1px solid #8ea6bf;
    image: url("{_CHECK_ICON_URL}");
}}
QRadioButton::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 8px;
}}
QRadioButton::indicator:unchecked {{
    background: #ffffff;
    border: 1px solid #8a939d;
}}
QRadioButton::indicator:unchecked:hover {{
    border: 1px solid {tokens.primary};
    background: {tokens.primary_soft};
}}
QRadioButton::indicator:checked {{
    background: #ffffff;
    border: 4px solid {tokens.primary};
    width: 9px;
    height: 9px;
    border-radius: 8px;
}}
QRadioButton::indicator:checked:hover {{
    border: 4px solid {tokens.primary_hover};
}}
QRadioButton::indicator:disabled {{
    background: #e4e7eb;
    border: 1px solid {tokens.text_weak};
}}
QCheckBox:disabled, QRadioButton:disabled {{
    color: {tokens.text_weak};
}}
QProgressBar {{
    background: {tokens.surface_muted};
    border: 1px solid {tokens.border_weak};
    border-radius: 3px;
    min-height: 10px;
    text-align: center;
    font-size: 11px;
    color: {tokens.text_secondary};
}}
QProgressBar::chunk {{
    background: {tokens.primary};
    border-radius: 2px;
}}
QProgressBar[compact="true"] {{
    min-height: 6px;
    max-height: 6px;
    border: none;
    border-radius: 3px;
}}
QProgressBar[compact="true"]::chunk {{
    border-radius: 3px;
}}
QSplitter::handle {{
    background: transparent;
}}
QSplitter::handle:horizontal {{
    width: 5px;
    margin: 2px 0;
}}
QSplitter::handle:vertical {{
    height: 5px;
    margin: 0 2px;
}}
QSplitter::handle:hover {{
    background: {tokens.primary_selected};
    border-radius: 2px;
}}
QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px 1px 2px 1px;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 8px;
    margin: 1px 2px 1px 2px;
}}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
    background: #c2c8cf;
    border-radius: 3px;
    min-height: 28px;
    min-width: 28px;
}}
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover {{
    background: #9aa2ac;
}}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
    background: transparent;
    border: none;
}}
QTabWidget::pane {{
    border: 1px solid {tokens.border};
    border-radius: 3px;
    background: {tokens.surface};
}}
QTabBar::tab {{
    background: {tokens.surface_muted};
    border: 1px solid {tokens.border};
    border-bottom: none;
    padding: 4px 10px;
    margin-right: 3px;
    color: {tokens.text_secondary};
    font-weight: 550;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
}}
QTabBar::tab:hover:!selected {{
    background: {tokens.hover};
    color: {tokens.text};
}}
QTabBar::tab:selected {{
    background: {tokens.surface};
    color: {tokens.text};
    font-weight: 650;
}}

QFrame[uiRole="pageHeader"] {{ background: transparent; border: none; }}
QLabel[uiRole="pageTitle"] {{ color: {tokens.text}; font-size: 19px; font-weight: 700; }}
QLabel[uiRole="pageDescription"], QLabel[uiRole="muted"] {{ color: {tokens.text_secondary}; }}
QFrame[uiRole="sectionSurface"], QFrame#card, QFrame#stepContentCard,
QFrame#configTableCard, QFrame#logCard {{
    background: {tokens.surface};
    border: 1px solid {tokens.border};
    border-radius: 4px;
}}
QFrame[uiRole="sectionSurface"][nested="true"] {{
    background: transparent;
    border: none;
    border-top: 1px solid {tokens.border_weak};
    border-radius: 0;
}}
QLabel[uiRole="sectionTitle"] {{ color: {tokens.text}; font-size: 14px; font-weight: 650; }}
QLabel[uiRole="fieldLabel"] {{ color: {tokens.text_secondary}; font-size: 11px; font-weight: 600; }}
QLabel[uiRole="statusBadge"] {{
    color: {tokens.neutral};
    background: {tokens.neutral_bg};
    border: 1px solid {tokens.border};
    border-radius: 3px;
    padding: 2px 7px;
    font-size: 11px;
    font-weight: 650;
}}
QLabel[uiRole="statusBadge"][tone="info"], QLabel[uiRole="statusBadge"][tone="running"] {{
    color: {tokens.primary};
    background: {tokens.primary_soft};
    border-color: #c5d6e6;
}}
QLabel[uiRole="statusBadge"][tone="success"] {{
    color: {tokens.success};
    background: {tokens.success_bg};
    border-color: #c3d9cb;
}}
QLabel[uiRole="statusBadge"][tone="warning"] {{
    color: {tokens.warning};
    background: {tokens.warning_bg};
    border-color: #e4cfa8;
}}
QLabel[uiRole="statusBadge"][tone="danger"] {{
    color: {tokens.danger};
    background: {tokens.danger_bg};
    border-color: #e2bfbc;
}}
QFrame[uiRole="hint"], QFrame#hintPanel {{
    background: {tokens.surface_subtle};
    border: 1px solid {tokens.border_weak};
    border-radius: 4px;
}}
QFrame[uiRole="statusBanner"] {{
    border: 1px solid {tokens.border};
    border-left: 3px solid {tokens.neutral};
    border-radius: 3px;
    background: {tokens.neutral_bg};
}}
QFrame[uiRole="statusBanner"][tone="info"], QFrame[uiRole="statusBanner"][tone="running"] {{
    background: {tokens.primary_soft};
    border-color: #c5d6e6;
    border-left: 3px solid {tokens.primary};
}}
QFrame[uiRole="statusBanner"][tone="success"] {{
    background: {tokens.success_bg};
    border-color: #c3d9cb;
    border-left: 3px solid {tokens.success};
}}
QFrame[uiRole="statusBanner"][tone="warning"] {{
    background: {tokens.warning_bg};
    border-color: #e4cfa8;
    border-left: 3px solid {tokens.warning};
}}
QFrame[uiRole="statusBanner"][tone="danger"] {{
    background: {tokens.danger_bg};
    border-color: #e2bfbc;
    border-left: 3px solid {tokens.danger};
}}
QFrame[uiRole="metric"] {{
    background: {tokens.surface_subtle};
    border: 1px solid {tokens.border_weak};
    border-radius: 3px;
}}
QLabel[uiRole="metricValue"] {{ color: {tokens.text}; font-size: 16px; font-weight: 700; }}
QLabel[uiRole="metricLabel"] {{ color: {tokens.text_secondary}; font-size: 11px; }}
QFrame[uiRole="emptyState"] {{
    background: {tokens.surface};
    border: 1px solid {tokens.border};
    border-radius: 4px;
}}
QLabel[uiRole="emptyStateTitle"] {{ color: {tokens.text}; font-size: 15px; font-weight: 650; }}
QLabel[uiRole="emptyStateDescription"] {{ color: {tokens.text_secondary}; }}
"""


def build_workspace_stylesheet(tokens: ThemeTokens = DEFAULT_TOKENS) -> str:
    return _foundation_stylesheet(tokens) + f"""
QMainWindow {{ background: {tokens.surface}; }}
QMenuBar {{ background: {tokens.surface}; border-bottom: 1px solid {tokens.border_weak}; padding: 3px 8px; }}
QMenuBar::item {{ padding: 5px 9px; border-radius: 2px; }}
QMenuBar::item:selected {{ background: {tokens.hover}; }}
QMenu {{ background: {tokens.surface}; border: 1px solid {tokens.border}; border-radius: 2px; padding: 3px; }}
QMenu::item {{ padding: 6px 12px; border-radius: 2px; }}
QMenu::item:selected {{ background: {tokens.primary_selected}; color: {tokens.primary}; }}
QStatusBar {{ background: {tokens.surface}; border-top: 1px solid {tokens.border_weak}; color: {tokens.text_secondary}; }}
QScrollArea#workflowScroll, QWidget#workflowScrollViewport, QWidget#workflowScrollContent {{ background: {tokens.surface}; }}
#sidebar {{ background: {tokens.surface}; border-right: 1px solid {tokens.border}; }}
#sidebarHeader, #sidebar QLabel, #sidebarFootnote {{ color: {tokens.text_secondary}; }}
#toolList {{ border: none; background: transparent; outline: none; padding: 2px; }}
#toolList::item {{ background: transparent; color: {tokens.text}; padding: 6px 9px; margin: 0; border-radius: 0; }}
#toolList::item:selected {{ background: {tokens.primary_selected}; color: {tokens.primary}; border-left: 3px solid {tokens.primary}; padding-left: 11px; font-weight: 600; }}
#toolList::item:hover:!selected {{ background: {tokens.hover}; }}
#contentShell, #surfaceCard, #stepSidebar {{ background: transparent; border: none; }}
#overviewCard {{ background: {tokens.surface}; border: 1px solid {tokens.border}; border-radius: 3px; }}
#overviewBadge {{ background: {tokens.primary_selected}; color: {tokens.primary}; border-radius: 2px; padding: 3px 9px; font-size: 11px; font-weight: 700; }}
#overviewTitle {{ color: {tokens.text}; font-size: 16px; font-weight: 700; }}
#overviewText, #overviewMeta, #fieldHint {{ color: {tokens.text_secondary}; }}
#miniStat {{ background: {tokens.surface_subtle}; border: 1px solid {tokens.border_weak}; border-radius: 2px; }}
#miniStatValue {{ color: {tokens.text}; font-size: 15px; font-weight: 700; }}
#miniStatLabel {{ color: {tokens.text_secondary}; font-size: 11px; font-weight: 600; }}
#configSection {{ background: transparent; border: none; border-top: 1px solid {tokens.border_weak}; }}
#configRow {{ background: transparent; border-bottom: 1px solid {tokens.border_weak}; }}
#configLabel {{ color: {tokens.text}; font-size: 14px; font-weight: 600; }}
"""


def build_labeling_stylesheet(tokens: ThemeTokens = DEFAULT_TOKENS) -> str:
    return build_workspace_stylesheet(tokens)


def build_trainer_stylesheet(tokens: ThemeTokens = DEFAULT_TOKENS) -> str:
    return build_workspace_stylesheet(tokens) + f"""
QFrame#statusCard, QFrame#navPanel {{ background: {tokens.surface}; border: 1px solid {tokens.border}; border-radius: 3px; }}
QListWidget#featureList {{ border: none; background: transparent; }}
QLabel#titleLabel {{ font-size: 20px; font-weight: 700; color: {tokens.text}; }}
QLabel#mutedLabel {{ color: {tokens.text_secondary}; }}
QLabel#statusBadge {{ font-weight: 700; padding: 4px 10px; border-radius: 2px; border: 1px solid {tokens.border}; }}
"""


def build_toolbox_stylesheet(tokens: ThemeTokens = DEFAULT_TOKENS) -> str:
    return _foundation_stylesheet(tokens) + f"""
QMainWindow#toolboxShell, QWidget#shellRoot {{ background: {tokens.canvas}; color: {tokens.text}; }}
QFrame#projectHeader {{ background: {tokens.surface}; border-bottom: 1px solid {tokens.border}; }}
QLabel#projectHeaderTitle {{ color: {tokens.text}; font-size: 16px; font-weight: 700; }}
QLabel#projectHeaderBreadcrumb {{ color: {tokens.text_secondary}; font-size: 11px; }}
QLabel#contextChip {{ color: {tokens.text_secondary}; background: transparent; border: none; padding: 4px 8px; }}
QPushButton#contextChip {{
    min-height: 28px;
    padding: 2px 10px;
    background: {tokens.surface_subtle};
    border: 1px solid {tokens.border_weak};
    border-radius: 4px;
    color: {tokens.text_secondary};
    font-size: 12px;
    font-weight: 550;
}}
QPushButton#contextChip:hover {{
    background: {tokens.hover};
    border-color: {tokens.border_strong};
    color: {tokens.text};
}}
QPushButton#contextChip[configured="true"] {{
    color: {tokens.text};
    background: {tokens.surface_subtle};
    border-color: {tokens.border};
}}
QPushButton#quickJumpButton {{
    min-height: 28px;
    padding: 2px 10px;
    background: {tokens.surface_subtle};
    border: 1px solid {tokens.border};
    border-radius: 4px;
    color: {tokens.text_secondary};
    font-size: 12px;
    font-weight: 500;
}}
QPushButton#quickJumpButton:hover {{
    background: {tokens.hover};
    border-color: #a6aeb7;
    color: {tokens.text};
}}
QPushButton#headerSettingsButton {{
    min-height: 28px;
    padding: 2px 11px;
}}
QPushButton#headerSettingsButton:checked {{
    background: {tokens.primary_selected};
    border-color: {tokens.primary};
    color: {tokens.primary_pressed};
    font-weight: 650;
}}
QFrame#navigationRail {{ background: {tokens.surface_muted}; border-right: 1px solid {tokens.border}; }}
QWidget#navigationContent {{ background: {tokens.surface_muted}; }}
QLabel#navigationBrand {{ color: {tokens.text}; font-size: 16px; font-weight: 700; letter-spacing: 1px; }}
QLabel#navigationSubtitle {{ color: {tokens.text_secondary}; font-size: 11px; }}
QLineEdit#navigationSearch {{
    min-height: 27px;
    padding: 1px 7px;
    font-size: 12px;
    background: {tokens.surface};
    border: 1px solid {tokens.border};
    border-radius: 4px;
}}
QLineEdit#navigationSearch:focus {{
    border: 1px solid {tokens.primary};
}}
QLabel#navigationSection {{
    color: {tokens.text_weak};
    font-size: 10px;
    font-weight: 700;
    padding: 9px 8px 3px 8px;
}}
QLabel#navigationEmpty {{
    color: {tokens.text_secondary};
    font-size: 12px;
    padding: 16px 8px;
}}
QPushButton#navigationItem {{
    text-align: left;
    color: #2c333a;
    background: transparent;
    border: none;
    border-left: 3px solid transparent;
    border-radius: 3px;
    min-height: 30px;
    padding: 3px 9px;
    font-weight: 500;
}}
QPushButton#navigationItem:hover {{
    background: #e1e6ec;
    color: {tokens.text};
}}
QPushButton#navigationItem:checked {{
    background: {tokens.primary_selected};
    color: {tokens.primary_pressed};
    border-left: 3px solid {tokens.primary};
    font-weight: 650;
}}
QPushButton#navigationItem[compact="true"] {{
    text-align: center;
    padding: 3px 2px;
    font-size: 11px;
    border-left: 2px solid transparent;
}}
QPushButton#navigationItem[compact="true"]:checked {{
    border-left: 2px solid {tokens.primary};
}}
QPushButton#navigationCollapse {{
    min-height: 26px;
    min-width: 26px;
    padding: 0 4px;
    border: 1px solid transparent;
    border-radius: 4px;
    background: transparent;
    color: {tokens.text_secondary};
    font-weight: 600;
}}
QPushButton#navigationCollapse:hover {{
    background: #dfe4ea;
    border-color: {tokens.border};
    color: {tokens.text};
}}
QPushButton#navigationCollapse:pressed {{
    background: #d4dbe3;
}}
QLabel#runtimeLabel {{ color: {tokens.text_secondary}; font-size: 10px; font-weight: 600; }}
QComboBox#runtimeSelector {{
    color: #30363b;
    background: {tokens.surface};
    border: 1px solid {tokens.border_strong};
    border-radius: 4px;
    min-height: 26px;
    padding: 1px 6px;
}}
QFrame#activityHost {{ background: {tokens.surface}; }}
QFrame#activityTitleBar {{ background: transparent; }}
QLabel#activityTitle {{ color: {tokens.text}; font-size: 20px; font-weight: 700; }}
QLabel#activityDescription {{ color: {tokens.text_secondary}; font-size: 12px; }}
QFrame#projectInspector {{ background: {tokens.surface}; border-left: 1px solid {tokens.border}; padding: 14px; }}
QWidget#inspectorContent {{ background: {tokens.surface}; }}
QLabel#inspectorTitle {{ color: {tokens.text}; font-size: 15px; font-weight: 700; }}
QLabel#inspectorSection {{ color: {tokens.text}; font-size: 12px; font-weight: 700; margin-top: 6px; }}
QLabel#inspectorSummary {{
    color: {tokens.text_secondary};
    background: {tokens.surface_subtle};
    border: 1px solid {tokens.border_weak};
    border-radius: 3px;
    padding: 6px 8px;
    font-size: 11px;
}}
QLabel#inspectorSummary[ready="true"] {{
    color: {tokens.success};
    background: {tokens.success_bg};
    border-color: #c3d9cb;
}}
QLabel#fieldLabel {{ color: {tokens.text_secondary}; font-size: 11px; font-weight: 600; }}
QPushButton#inspectorClose {{ min-width: 28px; max-width: 28px; padding: 0; }}
QListWidget#artifactList, QListWidget#artifactsActivityList {{ padding: 3px; }}
QFrame#taskStatusStrip {{
    background: {tokens.surface_subtle};
    border-top: 1px solid {tokens.border};
}}
QFrame#taskStatusStrip[tone="info"], QFrame#taskStatusStrip[tone="running"] {{
    background: {tokens.primary_soft};
    border-top: 1px solid #c5d6e6;
}}
QFrame#taskStatusStrip[tone="success"] {{
    background: {tokens.success_bg};
    border-top: 1px solid #c3d9cb;
}}
QFrame#taskStatusStrip[tone="warning"] {{
    background: {tokens.warning_bg};
    border-top: 1px solid #e4cfa8;
}}
QFrame#taskStatusStrip[tone="danger"] {{
    background: {tokens.danger_bg};
    border-top: 1px solid #e2bfbc;
}}
QLabel#taskStatusTitle {{ color: {tokens.text}; font-weight: 650; }}
QLabel#taskStatusSummary {{ color: {tokens.text_secondary}; }}
QProgressBar#taskStripProgress {{
    min-width: 90px;
    max-width: 140px;
    min-height: 6px;
    max-height: 6px;
    border: none;
    background: rgba(31, 35, 40, 24);
    border-radius: 3px;
}}
QProgressBar#taskStripProgress::chunk {{
    background: {tokens.primary};
    border-radius: 3px;
}}
QDialog#commandPalette {{
    background: {tokens.surface};
    border: 1px solid {tokens.border_strong};
    border-radius: 6px;
}}
QLineEdit#commandPaletteInput {{
    min-height: 36px;
    padding: 4px 10px;
    font-size: 14px;
    background: {tokens.surface};
    border: 1px solid {tokens.primary};
    border-radius: 4px;
}}
QListWidget#commandPaletteList {{
    background: {tokens.surface};
    border: 1px solid {tokens.border_weak};
    border-radius: 4px;
    padding: 3px;
}}
QListWidget#commandPaletteList::item {{
    padding: 7px 10px;
    border-radius: 3px;
}}
QListWidget#commandPaletteList::item:selected {{
    background: {tokens.primary_selected};
    color: {tokens.primary_pressed};
}}
QLabel#commandPaletteHint {{
    color: {tokens.text_weak};
    font-size: 11px;
}}
QFrame#overviewHero, QFrame#pipelineBanner, QFrame#activityCard, QFrame#pipelineStep, QFrame#cabfCard {{
    background: {tokens.surface};
    border: 1px solid {tokens.border};
    border-radius: 4px;
}}
QFrame#activityCard:hover {{
    background: {tokens.surface_subtle};
    border-color: {tokens.primary};
}}
QLabel#overviewHeroTitle, QLabel#pipelineTitle {{ color: {tokens.text}; font-size: 18px; font-weight: 700; }}
QLabel#overviewHeroText, QLabel#pipelineSubtitle, QLabel#activityCardDescription, QLabel#pipelineStepDescription, QLabel#pipelineHint, QLabel#cabfMuted, QLabel#cabfCardSubtitle {{ color: {tokens.text_secondary}; }}
QLabel#readinessBadge, QPushButton#readinessBadge, QLabel#pipelineStatus, QLabel#cabfBadge {{
    color: {tokens.primary};
    background: {tokens.primary_soft};
    border: 1px solid #c5d6e6;
    border-radius: 3px;
    padding: 4px 10px;
    font-weight: 700;
}}
QPushButton#readinessBadge:hover {{
    background: {tokens.primary_selected};
    border-color: {tokens.primary};
    color: {tokens.primary_pressed};
}}
QLabel#sectionTitle, QLabel#activityCardTitle, QLabel#pipelineStepTitle, QLabel#cabfCardTitle, QLabel#cabfSectionTitle {{ color: {tokens.text}; font-size: 15px; font-weight: 700; }}
QLabel#activityCardNumber {{ color: {tokens.primary}; font-size: 11px; font-weight: 700; }}
QLabel#pipelineStepNumber {{ color: #ffffff; background: #4b6f90; border-radius: 3px; font-weight: 700; }}
QLabel#pipelineStepState {{ color: {tokens.warning}; background: {tokens.warning_bg}; border-radius: 3px; padding: 3px 6px; }}
QLabel#pipelineStepState[complete="true"] {{ color: {tokens.success}; background: {tokens.success_bg}; }}
QLabel#overviewSummary, QLabel#cabfStatus {{ color: {tokens.neutral}; background: {tokens.neutral_bg}; border-radius: 3px; padding: 9px; }}
QLabel#cabfValidation {{ color: {tokens.neutral}; background: {tokens.neutral_bg}; border-radius: 3px; padding: 7px; }}
QLabel#cabfValidation[level="success"] {{ color: {tokens.success}; background: {tokens.success_bg}; }}
QLabel#cabfValidation[level="warning"] {{ color: {tokens.warning}; background: {tokens.warning_bg}; }}
QWidget#cabfCanvas {{ background: {tokens.canvas_dark}; border: 1px solid #4d5358; border-radius: 3px; }}
QFrame#embeddedPageHost {{ background: {tokens.surface}; }}
QFrame#embeddedPageHeader {{ background: {tokens.surface}; border-bottom: 1px solid {tokens.border}; padding-bottom: 8px; }}
QLabel#embeddedPageTitle {{ font-size: 17px; font-weight: 700; color: {tokens.text}; }}
QLabel#embeddedPageSubtitle {{ font-size: 12px; color: {tokens.text_secondary}; }}
QPushButton#embeddedBackButton {{ padding: 4px 10px; }}
QScrollArea#workflowScroll, QWidget#workflowScrollViewport, QWidget#workflowScrollContent {{ background: {tokens.surface}; }}
"""
