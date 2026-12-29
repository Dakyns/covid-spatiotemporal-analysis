# -*- coding: utf-8 -*-
"""
04_map_plot.py
--------------
世界分级填色疫情地图：按 ISO3 将 OWID 每日新增病例与 Natural Earth 110m
国界底图匹配，支持按日期筛选。

两种输出：
1. 静态 PNG（output/figures/world_new_cases_YYYY-MM-DD.png）
   - 优先使用 Geopandas 绘制；
   - 若当前环境未安装 Geopandas，则自动降级为“纯 Matplotlib 读取 GeoJSON”的
     同款分级填色图，保证脚本仍可独立运行。
2. 交互式 Plotly 图（由 app.py 调用 build_choropleth_figure 展示，可逐日筛选）。

单独运行：
    python src/04_map_plot.py                         # 批量生成代表日期静态地图
    python src/04_map_plot.py --date 2022-01-30       # 只生成指定日期
    python src/04_map_plot.py --metric new_cases_smoothed
    python src/04_map_plot.py --engine geopandas      # 强制使用 Geopandas
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib import font_manager
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath

try:  # Geopandas 为可选依赖：未安装时使用 Matplotlib 回退引擎
    import geopandas as gpd
except ImportError:  # pragma: no cover - 取决于运行环境
    gpd = None

# ===================== 配置区 =====================
CONFIGURED_ROOT = Path(r"D:\covid_analysis")
ROOT_DIR = Path(os.environ.get("COVID_ANALYSIS_ROOT", str(CONFIGURED_ROOT)))
if not (ROOT_DIR / "data").is_dir():
    # Linux 云主机 / Streamlit Community Cloud 等环境自动使用项目目录
    ROOT_DIR = Path(__file__).resolve().parent.parent
COVID_PATH = ROOT_DIR / "data" / "processed" / "covid_cleaned.csv"
WORLD_GEOJSON_PATH = ROOT_DIR / "data" / "raw" / "ne_110m_admin_0_countries.geojson"
FIG_DIR = ROOT_DIR / "output" / "figures"
BUNDLED_FONT_PATH = ROOT_DIR / "assets" / "fonts" / "NotoSansCJKsc-Regular.otf"

MAP_DPI = 190
WORLD_GEOJSON_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
    "geojson/ne_110m_admin_0_countries.geojson"
)

# 指标：OWID 原始字段 -> 中文名称
METRICS = {
    "new_cases": "当日新增病例",
    "new_cases_smoothed": "7 日移动平均新增病例",
}

# 分级填色（对数感的分级边界，便于跨日期比较）
BIN_EDGES = [-0.5, 0.5, 10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000, 1e15]
BIN_LABELS = [
    "0",
    "1–9",
    "10–99",
    "100–999",
    "1千–9千",
    "1万–9万",
    "10万–99万",
    "100万–999万",
    "≥1000万",
]
BIN_COLORS = [
    "#eff6ff",  # 0
    "#fff7bc",
    "#fee391",
    "#fec44f",
    "#fe9929",
    "#ec7014",
    "#cc4c02",
    "#993404",
    "#662506",
]
MISSING_COLOR = "#cbd5e1"
OCEAN_COLOR = "#f8fafc"

# 交互图使用 0—7 的 log10(value + 1) 色阶，与静态图的分级口径保持一致
PLOTLY_COLORSCALE = [
    [0.00, "#eff6ff"],
    [0.143, "#fff7bc"],
    [0.286, "#fee391"],
    [0.429, "#fec44f"],
    [0.571, "#fe9929"],
    [0.714, "#ec7014"],
    [0.857, "#cc4c02"],
    [1.00, "#662506"],
]

# 默认导出的代表日期（静态图输出）
DEFAULT_MAP_DATES = [
    "2020-12-31",
    "2021-12-31",
    "2022-01-30",
    "2022-12-23",
    "2023-12-31",
    "2024-12-31",
]

# 部分底图实体代码与 OWID 的差异（ISO3 优先；Kosovo 在 OWID 用 XKX）
GEO_CODE_FIX = {"KOS": "XKX"}


# ===================== 基础工具 =====================
def configure_chinese_plotting() -> None:
    bundled_font_name = None
    if BUNDLED_FONT_PATH.exists():
        try:
            font_manager.fontManager.addfont(str(BUNDLED_FONT_PATH))
            bundled_font_name = font_manager.FontProperties(
                fname=str(BUNDLED_FONT_PATH)
            ).get_name()
        except Exception as exc:
            print(f"[提示] 项目内置中文字体加载失败：{exc}")
    font_candidates = [
        "Microsoft YaHei",
        "SimHei",
        "DengXian",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    if bundled_font_name and bundled_font_name not in font_candidates:
        font_candidates.insert(3, bundled_font_name)
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = font_candidates
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"


def has_geopandas() -> bool:
    return gpd is not None


def _ensure_geojson(path: Path = WORLD_GEOJSON_PATH) -> Path:
    """底图必须随项目提供；缺失时给出明确的下载地址而不是静默失败。"""
    if not path.exists():
        raise FileNotFoundError(
            f"找不到世界底图文件：{path}\n"
            f"请下载 Natural Earth 110m 国界 GeoJSON 并保存到该路径：{WORLD_GEOJSON_URL}"
        )
    return path


def _iso_from_props(props: dict[str, Any]) -> str | None:
    """从 Natural Earth 属性中提取可靠的 ISO3：优先 ISO_A3，再回退 ISO_A3_EH/ADM0_A3。"""
    for key in ("ISO_A3", "ISO_A3_EH", "ADM0_A3"):
        value = props.get(key)
        if isinstance(value, str):
            code = value.strip().upper()
            if len(code) == 3 and code != "-99" and code.isalpha():
                return GEO_CODE_FIX.get(code, code)
    return None


def load_world_geojson(path: Path = WORLD_GEOJSON_PATH) -> dict[str, Any]:
    """读取世界底图，并给每个要素写入标准化的 properties.iso_code 供 Plotly 匹配。"""
    path = _ensure_geojson(path)
    with path.open("r", encoding="utf-8") as fh:
        geojson = json.load(fh)
    if not isinstance(geojson, dict) or not geojson.get("features"):
        raise ValueError(f"世界底图不是有效的 GeoJSON FeatureCollection：{path}")
    for feature in geojson["features"]:
        props = feature.setdefault("properties", {})
        props["iso_code"] = _iso_from_props(props)
    return geojson


def load_covid_map_data(path: Path = COVID_PATH) -> pd.DataFrame:
    """读取地图所需的最小字段集；保留原始 new_cases 与平滑列。"""
    if not path.exists():
        raise FileNotFoundError(
            f"找不到清洗后的疫情数据：{path}，请先运行 src/01_load_clean.py。"
        )
    cols = ["country", "iso_code", "date", "new_cases", "new_cases_smoothed"]
    df = pd.read_csv(
        path,
        usecols=lambda c: c in set(cols),
        parse_dates=["date"],
        low_memory=False,
    )
    df["iso_code"] = df["iso_code"].astype("string").str.strip().str.upper()
    df = df[df["iso_code"].str.fullmatch(r"[A-Z]{3}", na=False)].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    for col in ("new_cases", "new_cases_smoothed"):
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def available_metrics() -> list[str]:
    return list(METRICS)


def global_peak_date(df_covid: pd.DataFrame, metric: str = "new_cases") -> pd.Timestamp:
    """返回全球该指标合计最大的日期，作为 app 的默认地图日期。"""
    if metric not in METRICS:
        raise ValueError(f"未知指标：{metric}，可选：{list(METRICS)}")
    daily = df_covid.groupby("date")[metric].sum(min_count=1)
    if daily.empty or daily.notna().sum() == 0:
        raise ValueError("疫情数据为空，无法确定地图默认日期。")
    return pd.Timestamp(daily.idxmax()).normalize()


def latest_nonzero_date(df_covid: pd.DataFrame, metric: str = "new_cases") -> pd.Timestamp | None:
    """返回数据中全球该指标仍有正值的最后一天。"""
    daily = df_covid.groupby("date")[metric].sum(min_count=1).sort_index()
    positive = daily[daily > 0]
    if positive.empty:
        return None
    return pd.Timestamp(positive.index.max()).normalize()


def build_snapshot(
    df_covid: pd.DataFrame,
    target_date: str | pd.Timestamp,
    metric: str = "new_cases",
) -> pd.DataFrame:
    """构造指定日期的国家快照，返回列：iso_code, country, value。"""
    if metric not in METRICS:
        raise ValueError(f"未知指标：{metric}，可选：{list(METRICS)}")
    day = pd.Timestamp(target_date).normalize()
    day_df = df_covid[df_covid["date"] == day]
    if day_df.empty:
        raise ValueError(f"所选日期 {day:%Y-%m-%d} 没有疫情记录，请切换其他日期。")
    snapshot = (
        day_df[["iso_code", "country", metric]]
        .rename(columns={metric: "value"})
        .groupby("iso_code", as_index=False)
        .agg(country=("country", "first"), value=("value", "first"))
    )
    snapshot["value"] = pd.to_numeric(snapshot["value"], errors="coerce")
    snapshot.loc[~np.isfinite(snapshot["value"]), "value"] = np.nan
    snapshot.loc[snapshot["value"] < 0, "value"] = np.nan
    return snapshot.sort_values("iso_code").reset_index(drop=True)


def summarise_snapshot(snapshot: pd.DataFrame) -> dict[str, Any]:
    """汇总某日快照，供 app 展示文字解读与异常提示。"""
    valid = snapshot["value"].notna()
    positive = snapshot["value"] > 0
    top = (
        snapshot.loc[positive, ["country", "iso_code", "value"]]
        .sort_values("value", ascending=False)
        .head(5)
    )
    total = float(snapshot.loc[valid, "value"].sum())
    return {
        "countries_total": int(len(snapshot)),
        "countries_with_data": int(valid.sum()),
        "countries_positive": int(positive.sum()),
        "total_cases": total,
        "max_cases": float(snapshot["value"].max()) if valid.any() else np.nan,
        "top_countries": top.to_dict("records"),
    }


def _bin_color(value: float) -> str:
    if value is None or not np.isfinite(value):
        return MISSING_COLOR
    idx = int(np.searchsorted(BIN_EDGES, float(value), side="right") - 1)
    idx = min(max(idx, 0), len(BIN_COLORS) - 1)
    return BIN_COLORS[idx]


def _human_cases(value: float) -> str:
    if value >= 1e8:
        return f"{value / 1e8:.2f} 亿"
    if value >= 1e4:
        return f"{value / 1e4:.1f} 万"
    return f"{value:,.0f}"


def _add_static_colorbar(fig: plt.Figure, bottom: float = 0.10) -> None:
    cax = fig.add_axes([0.30, bottom, 0.40, 0.022])
    cmap = ListedColormap(BIN_COLORS)
    boundaries = np.arange(len(BIN_COLORS) + 1)
    norm = BoundaryNorm(boundaries, len(BIN_COLORS))
    cb = ColorbarBase(
        cax,
        cmap=cmap,
        norm=norm,
        boundaries=boundaries,
        ticks=boundaries[:-1] + 0.5,
        spacing="uniform",
        orientation="horizontal",
    )
    cb.outline.set_visible(False)
    cb.ax.set_xticklabels(BIN_LABELS, fontsize=8.2)
    cb.ax.tick_params(length=0, pad=2)
    cb.set_label("新增病例数（例，分级填色）", fontsize=9.5, labelpad=4)


def _add_static_legend_and_titles(
    fig: plt.Figure,
    ax: plt.Axes,
    title: str,
    subtitle: str,
    summary: dict[str, Any],
) -> None:
    ax.legend(
        handles=[Patch(facecolor=MISSING_COLOR, edgecolor="white", label="无数据 / 未匹配")],
        loc="lower left",
        bbox_to_anchor=(0.005, 0.015),
        frameon=True,
        facecolor="white",
        edgecolor="#e2e8f0",
        fontsize=8.5,
    )
    fig.suptitle(title, x=0.015, ha="left", fontsize=18, fontweight="bold", y=0.985)
    fig.text(0.015, 0.935, subtitle, ha="left", fontsize=10, color="#475569")
    fig.text(
        0.985,
        0.935,
        f"有数据：{summary['countries_with_data']} 个国家/地区   "
        f"合计：{_human_cases(summary['total_cases'])} 例",
        ha="right",
        fontsize=9.5,
        color="#475569",
    )
    fig.text(
        0.015,
        0.012,
        "数据来源：OWID compact（covid_cleaned.csv）；底图：Natural Earth 110m Admin 0 Countries。"
        "分级按数量级划分；灰色表示该日无数据或 110m 底图未覆盖的小型岛屿/地区。",
        ha="left",
        fontsize=8.2,
        color="#64748b",
    )


# ===================== 静态图（Geopandas） =====================
def _plot_static_geopandas(
    snapshot: pd.DataFrame,
    target_date: pd.Timestamp,
    metric: str,
    out_path: Path,
) -> Path:
    if gpd is None:  # pragma: no cover
        raise RuntimeError("当前环境未安装 Geopandas")
    world = gpd.read_file(_ensure_geojson())
    if world.crs is None:
        world = world.set_crs(epsg=4326)
    world["iso_code"] = world.apply(lambda row: _iso_from_props(row.to_dict()), axis=1)
    if "CONTINENT" in world.columns:
        world = world[world["CONTINENT"] != "Antarctica"]
    world = world[world.geometry.notna() & ~world.geometry.is_empty].copy()

    plot_gdf = world.merge(
        snapshot[["iso_code", "value"]], on="iso_code", how="left", validate="many_to_one"
    )

    fig, ax = plt.subplots(figsize=(15.2, 8.0))
    cmap = ListedColormap(BIN_COLORS)
    norm = BoundaryNorm(BIN_EDGES, cmap.N, clip=True)

    # 先铺底图（灰色），再叠加有数据的国家
    world.plot(ax=ax, color=MISSING_COLOR, edgecolor="white", linewidth=0.35, zorder=1)
    valid = plot_gdf[plot_gdf["value"].notna()].copy()
    if not valid.empty:
        valid.plot(
            column="value",
            ax=ax,
            cmap=cmap,
            norm=norm,
            edgecolor="white",
            linewidth=0.35,
            zorder=2,
        )
    ax.set_facecolor(OCEAN_COLOR)
    ax.set_axis_off()
    ax.set_xlim(-180, 180)
    ax.set_ylim(-58, 85)

    summary = summarise_snapshot(snapshot)
    metric_label = METRICS[metric]
    title = f"全球新增新冠病例空间分布 · {target_date:%Y-%m-%d}"
    subtitle = (
        f"指标：{metric_label}｜分级填色（数量级）｜"
        f"当日新增合计 {_human_cases(summary['total_cases'])} 例"
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.88, bottom=0.20)
    _add_static_colorbar(fig, bottom=0.115)
    _add_static_legend_and_titles(fig, ax, title, subtitle, summary)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=MAP_DPI, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


# ===================== 静态图（Geopandas 缺失时的回退） =====================
def _geometry_to_path(geometry: dict[str, Any]) -> MplPath | None:
    """把 GeoJSON Polygon/MultiPolygon 转成带孔洞的 Matplotlib Path。"""
    geom_type = geometry.get("type")
    coords = geometry.get("coordinates")
    if not coords:
        return None
    polygons = [coords] if geom_type == "Polygon" else coords if geom_type == "MultiPolygon" else []
    vertices: list[list[float]] = []
    codes: list[int] = []
    for polygon in polygons:
        for ring in polygon:
            arr = np.asarray(ring, dtype=float)
            if arr.ndim != 2 or arr.shape[0] < 3:
                continue
            if not np.allclose(arr[0], arr[-1]):
                arr = np.vstack([arr, arr[0]])
            vertices.extend(arr.tolist())
            codes.extend(
                [MplPath.MOVETO]
                + [MplPath.LINETO] * (len(arr) - 2)
                + [MplPath.CLOSEPOLY]
            )
    if not vertices:
        return None
    return MplPath(np.asarray(vertices, dtype=float), codes)


def _plot_static_matplotlib(
    snapshot: pd.DataFrame,
    target_date: pd.Timestamp,
    metric: str,
    out_path: Path,
) -> Path:
    geojson = load_world_geojson()
    value_map = {
        str(row.iso_code): float(row.value)
        for row in snapshot[["iso_code", "value"]].itertuples(index=False)
        if pd.notna(row.value)
    }

    fig, ax = plt.subplots(figsize=(15.2, 8.0))
    ax.set_facecolor(OCEAN_COLOR)
    for feature in geojson["features"]:
        props = feature.get("properties", {})
        if props.get("CONTINENT") == "Antarctica":
            continue
        geometry = feature.get("geometry") or {}
        path = _geometry_to_path(geometry)
        if path is None:
            continue
        iso_code = props.get("iso_code")
        value = value_map.get(str(iso_code), np.nan) if iso_code else np.nan
        ax.add_patch(
            PathPatch(
                path,
                facecolor=_bin_color(value),
                edgecolor="white",
                linewidth=0.28,
                zorder=2,
            )
        )
    ax.set_xlim(-180, 180)
    ax.set_ylim(-58, 85)
    ax.set_aspect("equal")
    ax.set_axis_off()

    summary = summarise_snapshot(snapshot)
    title = f"全球新增新冠病例空间分布 · {target_date:%Y-%m-%d}"
    subtitle = (
        f"指标：{METRICS[metric]}｜分级填色（数量级）｜"
        f"当日新增合计 {_human_cases(summary['total_cases'])} 例"
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.88, bottom=0.20)
    _add_static_colorbar(fig, bottom=0.115)
    _add_static_legend_and_titles(fig, ax, title, subtitle, summary)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=MAP_DPI, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


def plot_static_map(
    snapshot: pd.DataFrame,
    target_date: str | pd.Timestamp,
    metric: str = "new_cases",
    out_path: str | Path | None = None,
    engine: str = "auto",
) -> Path:
    """绘制静态地图并返回文件路径。engine: auto / geopandas / matplotlib。"""
    configure_chinese_plotting()
    if metric not in METRICS:
        raise ValueError(f"未知指标：{metric}，可选：{list(METRICS)}")
    day = pd.Timestamp(target_date).normalize()
    if out_path is None:
        stem = "world_new_cases" if metric == "new_cases" else "world_new_cases_smoothed"
        out_path = FIG_DIR / f"{stem}_{day:%Y-%m-%d}.png"
    out_path = Path(out_path)
    if engine not in {"auto", "geopandas", "matplotlib"}:
        raise ValueError("engine 只能是 auto、geopandas 或 matplotlib。")
    if engine == "geopandas" and gpd is None:
        raise RuntimeError(
            "当前环境未安装 Geopandas，无法使用 geopandas 引擎。"
            "请执行 pip install geopandas，或改用 engine='matplotlib'。"
        )
    use_geopandas = engine == "geopandas" or (engine == "auto" and gpd is not None)

    if use_geopandas:
        return _plot_static_geopandas(snapshot, day, metric, out_path)
    return _plot_static_matplotlib(snapshot, day, metric, out_path)


# ===================== 交互图（Plotly） =====================
def build_choropleth_figure(
    snapshot: pd.DataFrame,
    target_date: str | pd.Timestamp,
    metric: str = "new_cases",
    geojson: dict[str, Any] | None = None,
) -> go.Figure:
    """构建 Plotly 世界 Choropleth 图，供 Streamlit 直接展示。"""
    if metric not in METRICS:
        raise ValueError(f"未知指标：{metric}，可选：{list(METRICS)}")
    day = pd.Timestamp(target_date).normalize()
    if geojson is None:
        geojson = load_world_geojson()

    data = snapshot.copy()
    data["log_value"] = np.log10(data["value"].clip(lower=0) + 1.0)
    data["display_value"] = [
        "无数据" if pd.isna(v) else f"{float(v):,.0f} 例" for v in data["value"]
    ]
    customdata = np.column_stack(
        [
            data["display_value"].to_numpy(),
            data["country"].astype(str).to_numpy(),
        ]
    )

    max_value = data["value"].max() if data["value"].notna().any() else 0.0
    zmax = max(7.0, float(np.ceil(np.log10(max(float(max_value), 0.0) + 1.0))))
    tick_values = list(range(0, int(zmax) + 1))
    tick_labels = ["0"] + [_human_cases(10**tick - 1) for tick in tick_values[1:]]

    fig = go.Figure(
        go.Choropleth(
            locations=data["iso_code"],
            z=data["log_value"],
            customdata=customdata,
            geojson=geojson,
            featureidkey="properties.iso_code",
            locationmode="ISO-3",
            colorscale=PLOTLY_COLORSCALE,
            zmin=0,
            zmax=zmax,
            marker_line_width=0.35,
            marker_line_color="#ffffff",
            colorbar=dict(
                title=dict(text="新增病例（对数刻度）", side="right", font=dict(size=12)),
                tickvals=tick_values,
                ticktext=tick_labels,
                thickness=14,
                len=0.68,
                x=1.0,
                xpad=8,
                outlinewidth=0,
            ),
            hovertemplate=(
                "<b>%{customdata[1]}（%{location}）</b><br>"
                "新增病例：%{customdata[0]}<extra></extra>"
            ),
            name=METRICS[metric],
        )
    )
    fig.update_geos(
        projection_type="natural earth",
        showframe=False,
        showcoastlines=True,
        coastlinecolor="#ffffff",
        coastlinewidth=0.6,
        showland=True,
        landcolor=MISSING_COLOR,
        showcountries=True,
        countrycolor="#ffffff",
        countrywidth=0.5,
        showocean=True,
        oceancolor=OCEAN_COLOR,
        bgcolor=OCEAN_COLOR,
        lataxis_range=[-58, 85],
        lonaxis_range=[-180, 180],
    )
    fig.update_layout(
        title=dict(
            text=(
                f"<b>全球新增新冠病例空间分布 · {day:%Y-%m-%d}</b><br>"
                f"<span style='font-size:12px;color:#64748b'>指标：{METRICS[metric]}｜"
                "颜色为 log10(新增病例 + 1) 映射；灰色为无数据或底图未覆盖地区</span>"
            ),
            x=0.01,
            xanchor="left",
            y=0.97,
            yanchor="top",
            font=dict(size=18, color="#0f172a"),
        ),
        height=660,
        margin=dict(l=0, r=0, t=82, b=8),
        paper_bgcolor="white",
        showlegend=False,
        dragmode=False,
    )
    return fig


# ===================== 批量导出 =====================
def _default_dates(df_covid: pd.DataFrame, metric: str) -> list[str]:
    dates = list(DEFAULT_MAP_DATES)
    latest = latest_nonzero_date(df_covid, metric)
    if latest is not None:
        latest_str = f"{latest:%Y-%m-%d}"
        if latest_str not in dates:
            dates.append(latest_str)
    return dates


def generate_maps(
    dates: list[str] | None = None,
    metric: str = "new_cases",
    engine: str = "auto",
) -> list[Path]:
    """批量生成静态地图；可被 app 或其他脚本调用。返回输出路径列表。"""
    configure_chinese_plotting()
    df_covid = load_covid_map_data()
    if dates is None:
        dates = _default_dates(df_covid, metric)

    output_paths: list[Path] = []
    for date_text in dates:
        try:
            snapshot = build_snapshot(df_covid, date_text, metric)
            out_path = plot_static_map(
                snapshot,
                date_text,
                metric=metric,
                engine=engine,
            )
            summary = summarise_snapshot(snapshot)
            output_paths.append(out_path)
            print(
                f"已生成 {out_path.name}｜有数据国家 {summary['countries_with_data']} 个｜"
                f"合计约 {_human_cases(summary['total_cases'])} 例"
            )
        except (ValueError, FileNotFoundError) as exc:
            print(f"[跳过] {date_text}：{exc}")
    if not output_paths:
        raise RuntimeError("没有生成任何地图，请检查日期、指标与数据。")
    backend = "Geopandas" if (engine == "geopandas" or (engine == "auto" and gpd is not None)) else "Matplotlib 回退引擎"
    print(f"\n地图绘制完成，共 {len(output_paths)} 张，绘图引擎：{backend}")
    return output_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="生成全球新增病例分级填色地图")
    parser.add_argument(
        "--date",
        default=None,
        help="只生成指定日期，格式 YYYY-MM-DD；不传则批量生成代表日期",
    )
    parser.add_argument(
        "--metric",
        choices=list(METRICS),
        default="new_cases",
        help="地图指标：new_cases（当日新增）或 new_cases_smoothed（7日移动平均）",
    )
    parser.add_argument(
        "--engine",
        choices=["auto", "geopandas", "matplotlib"],
        default="auto",
        help="静态图绘图引擎，默认 auto（有 Geopandas 时优先使用）",
    )
    args = parser.parse_args()

    try:
        dates = [args.date] if args.date else None
        generate_maps(dates=dates, metric=args.metric, engine=args.engine)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[错误] {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
