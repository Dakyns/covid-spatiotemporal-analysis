# -*- coding: utf-8 -*-
"""
app.py
------
传染病时空传播分析与可视化系统 · Streamlit 交互网页主程序

运行：
    streamlit run src/app.py

页面：
① 数据预览：三张表的分页、搜索、筛选与当前页下载
② EDA 可视化：展示并下载 03 产出的分析图，附文字解读
③ 世界地图：调用 04 生成 Plotly 交互分级填色地图，日期/指标可筛选，附静态图下载
④ 预测指标汇总：MAE / MAPE 指标卡、分层筛选、排序、下载
⑤ 动态预测对比：调用 06 的 forecast_one_country，按 MAPE 四档现场随机抽样四国并绘制 2×2 对比图

说明：本文件不修改 05_forecast.py 与 06_analysis.py，仅读取其输出并调用 06 已定义的预测函数。
"""

from __future__ import annotations

import ast
import importlib.util
import io
import math
import os
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import font_manager

# ===================== 配置区（只需改这里） =====================
CONFIGURED_ROOT = Path(r"D:\covid_analysis")
ROOT_DIR = Path(os.environ.get("COVID_ANALYSIS_ROOT", str(CONFIGURED_ROOT)))
if not (ROOT_DIR / "data").is_dir():
    # 部署到 Linux 云主机等无 D 盘环境时，自动使用项目所在目录
    ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_DIR = ROOT_DIR / "output"
FIG_DIR = OUTPUT_DIR / "figures"

COVID_PATH = DATA_PROCESSED_DIR / "covid_cleaned.csv"
COVID_GZ_PATH = DATA_PROCESSED_DIR / "covid_cleaned.csv.gz"
FEATURE_PATH = OUTPUT_DIR / "country_feature.csv"
FEATURE_FALLBACK_PATH = DATA_PROCESSED_DIR / "country_feature.csv"
FORECAST_PATH = OUTPUT_DIR / "forecast_mae_result.csv"
SUMMARY_STAT_PATH = OUTPUT_DIR / "summary_stat.csv"
MAPE_DIST_PATH = OUTPUT_DIR / "mape_distribution.csv"

SCRIPT_03 = SRC_DIR / "03_eda_plot.py"
SCRIPT_04 = SRC_DIR / "04_map_plot.py"
SCRIPT_06 = SRC_DIR / "06_analysis.py"
BUNDLED_FONT_PATH = ROOT_DIR / "assets" / "fonts" / "NotoSansCJKsc-Regular.otf"

# MAPE 四档（与 06_analysis.py 中的 bins/labels 保持一致）
MAPE_BINS = [0, 10, 30, 100, np.inf]
MAPE_LABELS = [
    "<10%（优秀）",
    "10%~30%（良好）",
    "30%~100%（较差）",
    "≥100%（很差）",
]

# 数据预览只展示核心字段，避免一次把 190MB 源表的全部 70 列发送到浏览器
COVID_PREVIEW_COLS = [
    "country",
    "iso_code",
    "continent",
    "date",
    "total_cases",
    "new_cases",
    "new_cases_smoothed",
    "total_deaths",
    "new_deaths",
    "new_deaths_smoothed",
    "population",
    "population_density",
    "gdp_per_capita",
    "hospital_beds_per_thousand",
    "stringency_index",
    "reproduction_rate",
    "total_vaccinations",
    "people_fully_vaccinated",
    "missing_flag",
]

EDA_FIGURES = [
    (
        "trend_global.png",
        "全球新增病例时序趋势",
        "浅色为原始日值，深蓝线为 7 日移动平均，红点为全球单日报告峰值。",
        "全球报告病例在 2022 年初与 2022 年末出现两次明显高峰，2023 年后显著回落。"
        "原始日值保留了周末/集中上报造成的锯齿状波动，因此趋势判断以 7 日移动平均为主；"
        "2024 年后上报国家减少，序列尾部的低值应结合报告覆盖情况谨慎解读。",
    ),
    (
        "trend_top_countries.png",
        "重点国家新增病例趋势",
        "按 2020—2026 年累计报告新增病例选取前 6 个国家，绘制 7 日移动平均。",
        "美国、中国、印度、法国、德国、巴西的累计报告病例居前，但高峰时间和波形差异明显："
        "中国在 2022 年末出现一次极高的集中报告峰值，印度在 2021 年德尔塔波峰突出。"
        "国家间曲线高度受检测策略、报告口径和人口规模影响，不能只凭曲线高度直接比较疫情严重程度。",
    ),
    (
        "calendar_heatmap.png",
        "全球每日新增病例日历热力图",
        "横轴为周、纵轴为星期，颜色为 log10(日新增 + 1)，灰色表示无日期覆盖。",
        "日历热力图把 2020—2026 年放在同一条时间轴上，可以直观看到 2022 年颜色最深、"
        "报告最密集，2023 年后迅速变浅。同一周内不同星期的颜色差异，提示周末与周中上报节奏不同，"
        "这也是原始新增曲线存在周期性的原因之一。",
    ),
    (
        "corr_heatmap.png",
        "特征相关性热力图",
        "国家横截面上的 Spearman 秩相关；各格采用成对完整观测，样本量略有差异。",
        "左图展示疫情指标与社会、医疗、气候特征的相关系数，右图按与每百万人累计病例的相关性排序。"
        "人均 GDP、人类发展指数、预期寿命、病床数等呈正相关，反映了检测能力、报告体系与老龄化等结构性差异；"
        "极端贫困率、高温天数等呈负相关。相关不等于因果，也不能据此推断个体风险。",
    ),
    (
        "scatter_social_indicators.png",
        "病例与社会指标散点图",
        "每百万人累计病例分别对人口密度、人均 GDP、病床数、年均气温作图，双对数坐标并附拟合线。",
        "散点图显示每百万人累计病例与人均 GDP、病床数存在较明显的正向单调关系，与人口密度的关系较弱，"
        "与年均气温呈负向关系。橙色拟合线仅是对数坐标下的探索性趋势；国家点之间的差异还受到检测规模、"
        "年龄结构、疫苗接种和报告制度等未纳入变量的影响。",
    ),
]

PAGES = [
    "① 数据预览",
    "② EDA 可视化",
    "③ 世界疫情地图",
    "④ 预测指标汇总",
    "⑤ 动态预测对比",
]


# ===================== 基础工具 =====================
def _load_module_from_file(module_name: str, file_path: Path):
    """按路径加载以数字开头的脚本（如 04、06），并复用已加载模块。"""
    if module_name in sys.modules:
        return sys.modules[module_name]
    if not file_path.exists():
        raise FileNotFoundError(f"找不到脚本：{file_path}")
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载脚本：{file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def _configure_matplotlib() -> None:
    bundled_font_name = None
    if BUNDLED_FONT_PATH.exists():
        try:
            font_manager.fontManager.addfont(str(BUNDLED_FONT_PATH))
            bundled_font_name = font_manager.FontProperties(
                fname=str(BUNDLED_FONT_PATH)
            ).get_name()
        except Exception:
            pass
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


def _csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def _resolve_covid_path() -> Path:
    """本地优先读取未压缩清洗表；部署包可用 csv.gz 节省体积。"""
    for candidate in (COVID_PATH, COVID_GZ_PATH):
        if candidate.exists():
            return candidate
    return COVID_PATH


def _human_cases(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    if value >= 1e8:
        return f"{value / 1e8:.2f} 亿"
    if value >= 1e4:
        return f"{value / 1e4:.1f} 万"
    return f"{value:,.0f}"


def _newest_figure_paths(pattern: str = "*.png") -> list[Path]:
    if not FIG_DIR.exists():
        return []
    return sorted(FIG_DIR.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)


def _country_search_mask(series: pd.Series, keyword: str) -> pd.Series:
    return series.astype("string").str.contains(keyword, case=False, na=False, regex=False)


def _add_mape_level(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["mae"] = pd.to_numeric(out.get("mae"), errors="coerce").replace([np.inf, -np.inf], np.nan)
    out["mape"] = pd.to_numeric(out.get("mape"), errors="coerce").replace([np.inf, -np.inf], np.nan)
    out["mape_level"] = pd.cut(out["mape"], bins=MAPE_BINS, labels=MAPE_LABELS, right=False)
    return out


# ===================== 数据加载（带缓存） =====================
@st.cache_data(show_spinner=False)
def load_covid_preview() -> pd.DataFrame:
    covid_path = _resolve_covid_path()
    if not covid_path.exists():
        raise FileNotFoundError(
            f"找不到疫情清洗数据：{COVID_PATH}（或 covid_cleaned.csv.gz），"
            "请先运行 src/01_load_clean.py。"
        )
    df = pd.read_csv(
        covid_path,
        usecols=lambda c: c in set(COVID_PREVIEW_COLS),
        parse_dates=["date"],
        low_memory=False,
    )
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if "iso_code" in df.columns:
        df["iso_code"] = df["iso_code"].astype("string").str.upper()
    return df


@st.cache_data(show_spinner=False)
def load_features() -> pd.DataFrame:
    feature_path = FEATURE_PATH if FEATURE_PATH.exists() else FEATURE_FALLBACK_PATH
    if not feature_path.exists():
        raise FileNotFoundError(
            f"找不到国家特征表：{FEATURE_PATH}，请先运行 src/02_merge_data.py。"
        )
    df = pd.read_csv(feature_path, encoding="utf-8-sig")
    df["iso_code"] = df["iso_code"].astype(str).str.upper()
    return df


@st.cache_data(show_spinner=False)
def load_forecast_raw() -> pd.DataFrame:
    if not FORECAST_PATH.exists():
        raise FileNotFoundError(
            f"找不到预测结果：{FORECAST_PATH}，请先运行 src/05_forecast.py。"
        )
    df = pd.read_csv(FORECAST_PATH)
    if "country" not in df.columns:
        raise ValueError("forecast_mae_result.csv 缺少 country 列。")
    for col in ("mae", "mape"):
        if col not in df.columns:
            df[col] = np.nan
    return _add_mape_level(df)


@st.cache_resource(show_spinner=False)
def get_map04_module():
    return _load_module_from_file("covid_map_plot_04", SCRIPT_04)


@st.cache_data(show_spinner=False)
def load_map_data_cached() -> pd.DataFrame:
    module = get_map04_module()
    return module.load_covid_map_data(_resolve_covid_path())


@st.cache_data(show_spinner=False)
def load_world_geojson_cached() -> dict:
    module = get_map04_module()
    return module.load_world_geojson()


@st.cache_resource(show_spinner=False)
def get_forecast_function_from_06():
    """
    只读取 06_analysis.py 中 forecast_one_country 的函数定义及其导入语句。

    这样仍然调用 06 的原始预测函数（不修改、不重写 06），但不会执行 06 的
    顶层绘图/CSV 读取流程，既避免硬编码 Windows 路径，也显著减少启动耗时。
    """
    if not SCRIPT_06.exists():
        raise FileNotFoundError(f"找不到 06 预测脚本：{SCRIPT_06}")
    source = SCRIPT_06.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(SCRIPT_06))
    function_node = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "forecast_one_country"
        ),
        None,
    )
    if function_node is None:
        raise AttributeError("06_analysis.py 中未找到 forecast_one_country 函数。")
    import_nodes = [
        node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    module_node = ast.Module(body=[*import_nodes, function_node], type_ignores=[])
    ast.fix_missing_locations(module_node)
    namespace: dict[str, Any] = {}
    exec(compile(module_node, str(SCRIPT_06), "exec"), namespace)
    forecast_function = namespace.get("forecast_one_country")
    if not callable(forecast_function):
        raise AttributeError("06_analysis.py 的 forecast_one_country 不是可调用函数。")
    return forecast_function


@st.cache_data(show_spinner=False, max_entries=6)
def build_map_plotly_html(
    snapshot: pd.DataFrame,
    target_day: str,
    metric: str,
) -> str:
    """
    生成独立可运行的 Plotly HTML。

    不直接使用 st.plotly_chart，而是通过 iframe 嵌入完整的 Plotly HTML，
    避免 Streamlit 前端组件与特定 Plotly/浏览器版本之间的兼容性报错。
    """
    module = get_map04_module()
    geojson = load_world_geojson_cached()
    figure = module.build_choropleth_figure(
        snapshot,
        target_day,
        metric,
        geojson=geojson,
    )
    config = {
        "displaylogo": False,
        "responsive": True,
        "scrollZoom": False,
        "toImageButtonOptions": {
            "format": "png",
            "filename": f"world_covid_map_{target_day}_{metric}",
            "scale": 2,
        },
        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    }
    # include_plotlyjs=True 把 plotly.min.js 内嵌到页面里，不依赖 CDN，离线也能显示。
    return figure.to_html(
        include_plotlyjs=True,
        full_html=True,
        config=config,
    )


@st.cache_data(show_spinner=False, max_entries=6)
def build_static_map_png(
    snapshot: pd.DataFrame,
    target_day: str,
    metric: str,
) -> bytes:
    """服务端静态地图作为兼容备用；不经过浏览器 JS，确保始终可以展示同一份数据。"""
    module = get_map04_module()
    output_path = module.plot_static_map(
        snapshot,
        target_day,
        metric=metric,
        engine="auto",
    )
    return Path(output_path).read_bytes()


# ===================== 通用分页表 =====================
def paginate_dataframe(
    df: pd.DataFrame,
    key: str,
    page_size_options: tuple[int, ...] = (20, 50, 100),
    default_page_size: int = 20,
) -> pd.DataFrame:
    """显示分页控件并返回当前页数据；调用方负责 st.dataframe 与下载按钮。"""
    total = len(df)
    if total == 0:
        return df.iloc[0:0].copy()

    size_key = f"{key}_page_size"
    page_key = f"{key}_page"
    if size_key not in st.session_state:
        st.session_state[size_key] = default_page_size
    if page_key not in st.session_state:
        st.session_state[page_key] = 1

    chosen_size = st.selectbox(
        "每页显示行数",
        options=list(page_size_options),
        key=size_key,
    )
    page_size = int(chosen_size)
    total_pages = max(1, math.ceil(total / page_size))
    current = min(max(int(st.session_state[page_key]), 1), total_pages)
    st.session_state[page_key] = current

    col_prev, col_info, col_next = st.columns([1.0, 3.0, 1.0])
    with col_prev:
        if st.button(
            "上一页",
            key=f"{key}_prev",
            disabled=current <= 1,
            width="stretch",
        ):
            st.session_state[page_key] = current - 1
            st.rerun()
    with col_info:
        st.markdown(
            f"<div style='text-align:center; padding-top:0.4rem; color:#475569;'>"
            f"第 {current} / {total_pages} 页 · 共 {total:,} 行"
            f"</div>",
            unsafe_allow_html=True,
        )
    with col_next:
        if st.button(
            "下一页",
            key=f"{key}_next",
            disabled=current >= total_pages,
            width="stretch",
        ):
            st.session_state[page_key] = current + 1
            st.rerun()

    start = (current - 1) * page_size
    end = min(start + page_size, total)
    return df.iloc[start:end].copy()


# ===================== ① 数据预览 =====================
def _render_covid_preview_tab() -> None:
    st.markdown("**疫情清洗数据 `covid_cleaned.csv`**")
    st.caption(
        "展示国家、日期、病例/死亡、疫苗、人口与医疗等核心字段；完整字段保留在 190MB 的源文件中。"
    )
    try:
        df = load_covid_preview()
    except (FileNotFoundError, ValueError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        st.error(str(exc))
        return
    if df.empty:
        st.warning("疫情清洗数据为空，请检查 01 脚本与原始数据。")
        return

    c1, c2 = st.columns([1.4, 2.2])
    with c1:
        keyword = st.text_input(
            "搜索国家 / ISO3 代码",
            key="preview_covid_search",
            placeholder="例如 China 或 CHN",
        ).strip()
    with c2:
        continents = sorted(df.get("continent", pd.Series(dtype=str)).dropna().unique().tolist())
        selected_continents = st.multiselect(
            "大洲筛选（不选表示全部）",
            continents,
            key="preview_covid_continents",
        )

    c3, c4 = st.columns([2.4, 1.3])
    min_day = df["date"].min().date()
    max_day = df["date"].max().date()
    with c3:
        date_range = st.date_input(
            "日期范围",
            value=(min_day, max_day),
            min_value=min_day,
            max_value=max_day,
            key="preview_covid_dates",
        )
    with c4:
        only_positive = st.checkbox(
            "仅显示新增病例 > 0",
            key="preview_covid_positive",
            help="勾选后会排除当日新增为 0 或缺失的记录。",
        )

    filtered = df
    if keyword:
        mask = _country_search_mask(filtered["country"], keyword)
        if "iso_code" in filtered.columns:
            mask = mask | _country_search_mask(filtered["iso_code"], keyword)
        filtered = filtered[mask]
    if selected_continents and "continent" in filtered.columns:
        filtered = filtered[filtered["continent"].isin(selected_continents)]

    if isinstance(date_range, (tuple, list)):
        if len(date_range) == 2:
            start_day, end_day = date_range
        elif len(date_range) == 1:
            start_day = end_day = date_range[0]
        else:
            st.warning("请选择完整的日期范围。")
            return
    else:
        start_day = end_day = date_range
    start_ts = pd.Timestamp(start_day)
    end_ts = pd.Timestamp(end_day) + pd.Timedelta(days=1)
    filtered = filtered[(filtered["date"] >= start_ts) & (filtered["date"] < end_ts)]
    if only_positive:
        filtered = filtered[filtered["new_cases"] > 0]

    st.caption(f"筛选结果 {len(filtered):,} 行（源数据共 {len(df):,} 行）。")
    if filtered.empty:
        st.info("没有符合当前筛选条件的疫情记录，请放宽搜索、日期或大洲条件。")
        return

    page_df = paginate_dataframe(filtered, "preview_covid", default_page_size=50)
    display = page_df.copy()
    if "date" in display.columns:
        display["date"] = display["date"].dt.date
    st.dataframe(display, width="stretch", hide_index=True, height=470)
    st.download_button(
        "下载当前页 CSV",
        data=_csv_bytes(page_df),
        file_name="covid_cleaned_current_page.csv",
        mime="text/csv",
        key="preview_covid_download",
    )


def _render_feature_preview_tab() -> None:
    st.markdown("**国家特征表 `country_feature.csv`**")
    st.caption(
        "一国一行。人口密度、人均 GDP、病床等来自 OWID 静态字段；气候指标来自世界银行 2020 基准年。"
        " `feature_missing_count` 记录该国缺失的特征数。"
    )
    try:
        df = load_features()
    except (FileNotFoundError, ValueError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        st.error(str(exc))
        return
    if df.empty:
        st.warning("国家特征表为空，请重新运行 02_merge_data.py。")
        return

    c1, c2, c3 = st.columns([1.4, 1.8, 1.3])
    with c1:
        keyword = st.text_input(
            "搜索国家 / ISO3 代码",
            key="preview_feature_search",
            placeholder="例如 Brazil 或 BRA",
        ).strip()
    with c2:
        continents = sorted(df["continent"].dropna().unique().tolist()) if "continent" in df else []
        selected_continents = st.multiselect(
            "大洲筛选（不选表示全部）",
            continents,
            key="preview_feature_continents",
        )
    with c3:
        only_missing = st.checkbox(
            "仅显示存在缺失特征的国家",
            key="preview_feature_missing",
        )

    filtered = df
    if keyword:
        mask = _country_search_mask(filtered["country"], keyword)
        if "iso_code" in filtered.columns:
            mask = mask | _country_search_mask(filtered["iso_code"], keyword)
        filtered = filtered[mask]
    if selected_continents:
        filtered = filtered[filtered["continent"].isin(selected_continents)]
    if only_missing and "feature_missing_count" in filtered.columns:
        filtered = filtered[filtered["feature_missing_count"] > 0]

    st.caption(f"筛选结果 {len(filtered):,} 行（特征表共 {len(df):,} 个国家/地区）。")
    if filtered.empty:
        st.info("没有符合当前筛选条件的国家特征记录。")
        return

    page_df = paginate_dataframe(filtered, "preview_feature", default_page_size=20)
    st.dataframe(page_df, width="stretch", hide_index=True, height=470)
    st.download_button(
        "下载当前页 CSV",
        data=_csv_bytes(page_df),
        file_name="country_feature_current_page.csv",
        mime="text/csv",
        key="preview_feature_download",
    )


def _render_forecast_preview_tab() -> None:
    st.markdown("**预测指标表 `forecast_mae_result.csv`**")
    st.caption(
        "由 05_forecast.py 对全部国家批量执行 Holt-Winters 后输出；MAPE 为空表示测试期真实新增为 0，"
        "无法计算相对误差，因此在分层时会被过滤。"
    )
    try:
        df = load_forecast_raw()
    except (FileNotFoundError, ValueError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        st.error(str(exc))
        return
    if df.empty:
        st.warning("预测指标表为空，请检查 05 脚本的运行日志。")
        return

    c1, c2, c3 = st.columns([1.4, 1.8, 1.2])
    with c1:
        keyword = st.text_input(
            "搜索国家/地区",
            key="preview_forecast_search",
            placeholder="例如 Japan",
        ).strip()
    with c2:
        selected_levels = st.multiselect(
            "MAPE 误差等级（不选表示全部）",
            MAPE_LABELS,
            key="preview_forecast_levels",
        )
    with c3:
        valid_only = st.checkbox(
            "仅显示 MAPE 有效",
            key="preview_forecast_valid",
        )

    filtered = df
    if keyword:
        filtered = filtered[_country_search_mask(filtered["country"], keyword)]
    if selected_levels:
        filtered = filtered[filtered["mape_level"].isin(selected_levels)]
    if valid_only:
        filtered = filtered[filtered["mape"].notna()]

    st.caption(f"筛选结果 {len(filtered):,} 行（预测表共 {len(df):,} 行）。")
    if filtered.empty:
        st.info("没有符合当前筛选条件的预测记录。")
        return

    page_df = paginate_dataframe(filtered, "preview_forecast", default_page_size=20)
    st.dataframe(page_df, width="stretch", hide_index=True, height=470)
    st.download_button(
        "下载当前页 CSV",
        data=_csv_bytes(page_df),
        file_name="forecast_mae_current_page.csv",
        mime="text/csv",
        key="preview_forecast_download",
    )


def render_data_preview() -> None:
    st.header("① 数据预览")
    st.markdown(
        "三张核心表统一支持**搜索、筛选、分页**，并可下载当前页。"
        "疫情清洗表按“国家 + 日期”组织，国家特征表为一国一行，预测指标表为 05 的批量结果。"
    )
    tab_covid, tab_feature, tab_forecast = st.tabs(
        ["疫情清洗数据", "国家特征表", "预测指标表"]
    )
    with tab_covid:
        _render_covid_preview_tab()
    with tab_feature:
        _render_feature_preview_tab()
    with tab_forecast:
        _render_forecast_preview_tab()


# ===================== ② EDA 可视化 =====================
def render_eda() -> None:
    st.header("② EDA 可视化")
    st.markdown(
        "展示 03_eda_plot.py 批量生成的五张分析图。每张图都有文字解读和 PNG 下载；"
        "如刚更新过数据，请重新运行 `python src/03_eda_plot.py`。"
    )
    st.caption(f"图片目录：{FIG_DIR}")

    missing_files: list[str] = []
    for file_name, title, subtitle, interpretation in EDA_FIGURES:
        path = FIG_DIR / file_name
        with st.container(border=True):
            st.subheader(title)
            st.caption(subtitle)
            if not path.exists():
                missing_files.append(file_name)
                st.warning(
                    f"尚未生成 `{file_name}`。请先运行 `python src/03_eda_plot.py`，"
                    "并确认 01、02 的输出已存在。"
                )
                continue
            st.image(str(path), width="stretch")
            st.markdown(f"**解读：** {interpretation}")
            st.download_button(
                f"下载 {file_name}",
                data=path.read_bytes(),
                file_name=file_name,
                mime="image/png",
                key=f"eda_download_{file_name}",
            )

    if missing_files:
        st.info(
            "缺失图片：" + "、".join(missing_files) + "。运行 03 后刷新本页面即可显示。"
        )
    else:
        st.success("五张 EDA 图均已加载，可直接下载。")


# ===================== ③ 世界疫情地图 =====================
def _set_widget_state(key: str, value: Any) -> None:
    st.session_state[key] = value


def render_map() -> None:
    st.header("③ 世界疫情地图")
    st.markdown(
        "调用 04_map_plot.py 的同一套 ISO3 匹配与分级填色逻辑，生成可交互世界地图。"
        "地图展示**新增病例的空间分布**，支持逐日日期筛选，并可切换当日新增与 7 日移动平均。"
    )
    try:
        module = get_map04_module()
    except Exception as exc:
        st.error(f"04 地图模块加载失败：{exc}")
        return

    try:
        df_map = load_map_data_cached()
        geojson = load_world_geojson_cached()
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"地图数据加载失败：{exc}")
        return

    if df_map.empty:
        st.error("疫情数据为空，无法生成地图。")
        return

    min_day = df_map["date"].min().date()
    max_day = df_map["date"].max().date()
    try:
        peak_day = module.global_peak_date(df_map, "new_cases").date()
        latest_nonzero = module.latest_nonzero_date(df_map, "new_cases")
    except ValueError as exc:
        st.error(str(exc))
        return

    # 日期控件 + 快捷定位按钮（回调在 rerun 前写入 widget 状态）
    if "map_date_input" not in st.session_state:
        st.session_state["map_date_input"] = peak_day

    c_date, c_metric = st.columns([1.3, 2.1])
    with c_date:
        selected_day = st.date_input(
            "选择日期（可逐日筛选）",
            min_value=min_day,
            max_value=max_day,
            key="map_date_input",
        )
    with c_metric:
        metric_label = st.radio(
            "地图指标",
            options=["当日新增病例", "7 日移动平均新增病例"],
            key="map_metric",
            horizontal=True,
        )
    metric = "new_cases" if metric_label == "当日新增病例" else "new_cases_smoothed"

    preset_candidates = [
        ("全球峰值日", peak_day),
        ("2020 年末", date(2020, 12, 31)),
        ("2022 年末", date(2022, 12, 23)),
    ]
    if latest_nonzero is not None:
        preset_candidates.append(("数据末期", latest_nonzero.date()))
    presets = [(label, day) for label, day in preset_candidates if min_day <= day <= max_day]
    if presets:
        preset_cols = st.columns(len(presets))
        for col, (label, day) in zip(preset_cols, presets):
            col.button(
                f"{label}（{day:%Y-%m-%d}）",
                key=f"map_preset_{label}",
                on_click=_set_widget_state,
                args=("map_date_input", day),
                width="stretch",
            )

    try:
        snapshot = module.build_snapshot(df_map, selected_day, metric)
    except (ValueError, KeyError) as exc:
        st.warning(f"{selected_day:%Y-%m-%d}：{exc}")
        return
    except Exception as exc:
        st.error(f"生成快照失败：{exc}")
        return

    summary = module.summarise_snapshot(snapshot)
    geo_codes = {
        feature.get("properties", {}).get("iso_code")
        for feature in geojson.get("features", [])
        if feature.get("properties", {}).get("iso_code")
    }
    matched = int(snapshot["iso_code"].isin(geo_codes).sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "有数据国家/地区",
        f"{summary['countries_with_data']:,}",
        f"共 {len(snapshot):,} 个",
        delta_color="off",
    )
    c2.metric(
        f"{'当日' if metric == 'new_cases' else '7日均值'}合计",
        f"{_human_cases(summary['total_cases'])} 例",
    )
    c3.metric("报告新增 > 0", f"{summary['countries_positive']:,} 个")
    c4.metric("底图匹配", f"{matched} / {len(snapshot)}", "ISO3 匹配", delta_color="off")

    if summary["countries_positive"] == 0:
        st.warning(
            f"{selected_day:%Y-%m-%d} 所有国家的新增病例均为 0 或缺失，地图暂时没有可比信号。"
            "建议切换日期，或改用“7 日移动平均新增病例”。"
        )

    if summary["countries_positive"] > 0:
        top_text = "、".join(
            f"**{item['country']}**（{_human_cases(item['value'])} 例）"
            for item in summary["top_countries"]
        )
        st.markdown(
            f"**解读：** {selected_day:%Y年%m月%d日} 共 {summary['countries_with_data']} 个国家/地区有报告，"
            f"新增合计约 {_human_cases(summary['total_cases'])} 例；报告病例最多的为 {top_text}。"
            "颜色越深表示数量级越高；灰色表示该日无数据，或 110m 世界底图未覆盖的小型岛国/地区。"
            "单日数据受周末与集中上报影响，可切换到 7 日移动平均观察更稳定的空间格局。"
        )
    else:
        st.markdown(
            "**解读：** 当前日期没有正的新增报告，建议关注 2022 年前后的高峰日期或使用 7 日移动平均。"
        )

    day_text = selected_day.strftime("%Y-%m-%d")
    try:
        with st.spinner("正在渲染交互地图..."):
            map_html = build_map_plotly_html(snapshot, day_text, metric)
    except Exception as exc:
        st.error(f"交互地图生成失败：{exc}")
        map_html = ""

    if map_html:
        st.markdown("#### 交互式疫情地图（Plotly，独立 iframe 渲染）")
        # 直接嵌入独立 HTML，而不是使用 st.plotly_chart：
        # 这是为了规避 Streamlit Plotly 组件在部分浏览器上的前端兼容报错。
        st.iframe(map_html, height=720)
    else:
        st.warning("交互地图生成失败，请展开下方“静态地图备用”查看同一日期地图。")

    st.caption(
        "底图：Natural Earth 110m Admin 0 Countries；图中颜色为 log10(新增病例 + 1) 映射，"
        "悬停可查看国家/地区名称与当日病例数。可使用图表右上角工具栏导出 PNG 或下载离线 HTML。"
        "若浏览器扩展、显卡驱动或旧版浏览器导致交互地图无法显示，可展开下方静态地图备用。"
    )

    if map_html:
        try:
            st.download_button(
                "下载当前交互地图 HTML",
                data=map_html.encode("utf-8"),
                file_name=f"world_covid_map_{selected_day}_{metric}.html",
                mime="text/html",
                key="map_html_download",
            )
        except Exception as exc:
            st.warning(f"HTML 导出失败：{exc}")

    with st.expander("静态地图备用（不依赖 Plotly，可直接下载）", expanded=False):
        st.caption(
            "静态图由 04_map_plot.py 在服务端生成：有 Geopandas 时使用 Geopandas，"
            "否则自动回退到 Matplotlib；与上方交互地图使用同一份日期快照和指标。"
        )
        try:
            with st.spinner("正在生成静态地图..."):
                static_png = build_static_map_png(snapshot, day_text, metric)
            st.image(
                static_png,
                caption=f"{day_text}｜{'当日新增病例' if metric == 'new_cases' else '7 日移动平均新增病例'}",
                width="stretch",
            )
            st.download_button(
                "下载当前日期静态地图 PNG",
                data=static_png,
                file_name=(
                    f"world_new_cases_{day_text}.png"
                    if metric == "new_cases"
                    else f"world_new_cases_smoothed_{day_text}.png"
                ),
                mime="image/png",
                key="map_static_download",
                width="stretch",
            )
        except Exception as exc:
            st.error(f"静态地图导出失败：{exc}")

    if presets:
        st.caption(
            "底图覆盖说明：Natural Earth 110m 只包含约 177 个陆地实体，OWID 中的小型岛屿、"
            "属地和部分特殊地区（如香港、澳门、台湾等）可能没有独立多边形，因此未匹配并不代表没有病例。"
        )

    # 展示 04 脚本批量导出的静态地图
    static_maps = sorted(
        FIG_DIR.glob("world_new_cases*.png"),
        key=lambda p: p.name,
    )
    with st.expander(f"查看 04 批量导出的静态地图（{len(static_maps)} 张，可下载）", expanded=False):
        if not static_maps:
            st.info(
                "还没有静态地图文件。可先点击上方“导出当前日期静态 PNG”，"
                "或运行 `python src/04_map_plot.py` 批量生成代表日期地图。"
            )
        else:
            for start_idx in range(0, len(static_maps), 2):
                cols = st.columns(2)
                for col, image_path in zip(cols, static_maps[start_idx : start_idx + 2]):
                    with col:
                        st.image(str(image_path), caption=image_path.name, width="stretch")
                        st.download_button(
                            f"下载 {image_path.name}",
                            data=image_path.read_bytes(),
                            file_name=image_path.name,
                            mime="image/png",
                            key=f"static_map_download_{image_path.name}",
                        )


# ===================== ④ 预测指标汇总 =====================
def render_forecast_summary() -> None:
    st.header("④ 预测指标汇总")
    st.markdown(
        "展示 05_forecast.py 对全部国家做 Holt-Winters 预测后得到的 **MAE** 与 **MAPE**。"
        "MAE 与新增病例同单位（例）；MAPE 为相对误差（%）。"
    )
    try:
        df = load_forecast_raw()
    except (FileNotFoundError, ValueError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        st.error(str(exc))
        return
    if df.empty:
        st.warning("预测指标表为空，无法汇总。请检查 05 的运行环境与数据。")
        return

    mae_valid = df["mae"].dropna()
    mape_valid = df["mape"].dropna()
    st.caption(
        f"预测表共 {len(df):,} 行；MAE 有效 {len(mae_valid):,} 国，MAPE 有效 {len(mape_valid):,} 国。"
        "MAPE 为空（病例为 0 无法计算）的国家不参与四档分层。"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("预测国家/地区数", f"{len(df):,}")
    c2.metric(
        "MAE 有效国家",
        f"{len(mae_valid):,}",
        f"均值 {mae_valid.mean():,.2f}" if not mae_valid.empty else None,
        delta_color="off",
    )
    c3.metric(
        "MAPE 有效国家",
        f"{len(mape_valid):,}",
        f"中位数 {mape_valid.median():.2f}%" if not mape_valid.empty else None,
        delta_color="off",
    )
    c4.metric(
        "MAPE 均值",
        f"{mape_valid.mean():.2f}%" if not mape_valid.empty else "—",
        f"标准差 {mape_valid.std():.2f}%" if len(mape_valid) > 1 else None,
        delta_color="off",
    )

    tier_counts = (
        df.loc[df["mape_level"].notna(), "mape_level"]
        .value_counts()
        .reindex(MAPE_LABELS, fill_value=0)
    )
    st.markdown("**MAPE 分档分布：** " + "；".join(
        f"{label}：{int(count)} 国" for label, count in tier_counts.items()
    ))

    st.info(
        "解读：MAPE 指标仅对测试期真实新增病例大于 0 的国家有效，因此有效国家数明显少于 MAE。"
        "MAPE 很大通常说明该国测试期病例量小、序列接近 0 或预测模型难以捕捉突变，"
        "并不等同于防控效果差；大型国家或病例高发国家的绝对误差 MAE 往往更大，应结合两者判断。"
    )

    with st.container(border=True):
        c1, c2 = st.columns([1.4, 1.8])
        with c1:
            keyword = st.text_input(
                "搜索国家/地区",
                key="forecast_search",
                placeholder="例如 United States",
            ).strip()
        with c2:
            selected_levels = st.multiselect(
                "按 MAPE 误差等级筛选（不选表示全部）",
                MAPE_LABELS,
                key="forecast_levels",
            )
        c3, c4, c5 = st.columns([1.0, 1.2, 1.5])
        with c3:
            valid_only = st.checkbox("仅显示 MAPE 有效", key="forecast_valid_only")
        with c4:
            sort_column_label = st.selectbox("排序字段", ["MAPE", "MAE"], key="forecast_sort_col")
        with c5:
            sort_direction_label = st.radio(
                "排序方向",
                ["升序", "降序"],
                key="forecast_sort_dir",
                horizontal=True,
            )

    filtered = df
    if keyword:
        filtered = filtered[_country_search_mask(filtered["country"], keyword)]
    if selected_levels:
        filtered = filtered[filtered["mape_level"].isin(selected_levels)]
    if valid_only:
        filtered = filtered[filtered["mape"].notna()]

    sort_column = "mape" if sort_column_label == "MAPE" else "mae"
    filtered = filtered.sort_values(
        sort_column,
        ascending=(sort_direction_label == "升序"),
        na_position="last",
        kind="mergesort",
    )

    st.caption(f"筛选结果 {len(filtered):,} 行。点击表头也可进行前端排序。")
    if filtered.empty:
        st.info("没有符合当前筛选条件的预测记录。")
        return

    page_df = paginate_dataframe(filtered, "forecast_summary", default_page_size=20)
    display = page_df[["country", "mae", "mape", "mape_level"]].copy()
    display["mape_level"] = display["mape_level"].astype("string").fillna("—")
    display = display.rename(
        columns={
            "country": "国家/地区",
            "mae": "MAE",
            "mape": "MAPE (%)",
            "mape_level": "MAPE 等级",
        }
    )
    st.dataframe(
        display,
        width="stretch",
        hide_index=True,
        height=470,
        column_config={
            "MAE": st.column_config.NumberColumn("MAE", help="平均绝对误差，单位：例"),
            "MAPE (%)": st.column_config.NumberColumn("MAPE (%)", help="平均绝对百分比误差"),
        },
    )
    st.download_button(
        "下载当前筛选结果 CSV",
        data=_csv_bytes(filtered[["country", "mae", "mape", "mape_level"]]),
        file_name="forecast_mae_filtered.csv",
        mime="text/csv",
        key="forecast_summary_download",
    )

    tier_chart_df = pd.DataFrame(
        {"误差等级": MAPE_LABELS, "国家数": [int(tier_counts[label]) for label in MAPE_LABELS]}
    )
    st.markdown("**MAPE 四档国家数**")
    st.bar_chart(
        tier_chart_df,
        x="误差等级",
        y="国家数",
        horizontal=True,
        height=270,
    )

    with st.expander("查看 06 输出的统计汇总表", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            if SUMMARY_STAT_PATH.exists():
                try:
                    summary_df = pd.read_csv(SUMMARY_STAT_PATH, encoding="utf-8")
                    st.markdown("`summary_stat.csv`")
                    st.dataframe(summary_df, width="stretch", hide_index=True)
                except Exception as exc:
                    st.warning(f"summary_stat.csv 读取失败：{exc}")
            else:
                st.info("尚未生成 summary_stat.csv，请先运行 06_analysis.py。")
        with c2:
            if MAPE_DIST_PATH.exists():
                try:
                    dist_df = pd.read_csv(MAPE_DIST_PATH, encoding="utf-8")
                    st.markdown("`mape_distribution.csv`")
                    st.dataframe(dist_df, width="stretch", hide_index=True)
                except Exception as exc:
                    st.warning(f"mape_distribution.csv 读取失败：{exc}")
            else:
                st.info("尚未生成 mape_distribution.csv，请先运行 06_analysis.py。")


# ===================== ⑤ 动态预测对比 =====================
def _sample_four_tiers(
    valid_df: pd.DataFrame,
    previous: list[dict] | None = None,
) -> list[dict]:
    """从 MAPE 有效国家中按四档各随机抽 1 国。"""
    if valid_df is None or len(valid_df) == 0:
        raise RuntimeError(
            "没有可用的有效 MAPE 样本。请确认 05 已输出预测结果。"
        )
    previous_countries = {
        str(item.get("country"))
        for item in (previous or [])
        if item.get("country")
    }
    samples: list[dict] = []
    for level in MAPE_LABELS:
        group = valid_df[valid_df["mape_level"].astype(str) == str(level)]
        if group.empty:
            samples.append({"country": None, "level": str(level), "mape": np.nan})
            continue
        options = group
        if len(group) > 1:
            non_repeat = group[~group["country"].astype(str).isin(previous_countries)]
            if not non_repeat.empty:
                options = non_repeat
        pick = options.sample(n=1).iloc[0]
        samples.append(
            {
                "country": str(pick["country"]),
                "level": str(level),
                "mape": float(pick["mape"]),
            }
        )
    if all(sample["country"] is None for sample in samples):
        raise RuntimeError("MAPE 四档均无有效国家，无法进行分层抽样。")
    return samples


def _dynamic_forecast_figure(
    forecast_func: Any,
    samples: list[dict],
) -> tuple[bytes, list[str]]:
    """现场绘制 2×2 对比图，返回 PNG 字节和失败国家说明。"""
    _configure_matplotlib()
    if not callable(forecast_func):
        raise AttributeError("06_analysis.py 未暴露可调用的 forecast_one_country 函数。")
    df_all = load_covid_preview()
    if not isinstance(df_all, pd.DataFrame) or df_all.empty:
        raise RuntimeError("疫情清洗数据为空，无法进行动态预测。")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes_flat = axes.flatten()
    failures: list[str] = []

    for ax, item in zip(axes_flat, samples):
        country = item.get("country")
        level = item.get("level", "")
        mape = item.get("mape", np.nan)

        if not country:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.text(
                0.5,
                0.5,
                f"该误差档暂无有效国家\n{level}",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=13,
                color="#64748b",
            )
            ax.set_title(f"{level}｜无有效样本", fontsize=11)
            continue

        df_country = df_all[df_all["country"] == country].copy()
        if df_country.empty:
            failures.append(f"{country}（{level}）：原始数据中找不到该国家")
            ax.text(0.5, 0.5, "无原始数据\n无法预测", ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{country}｜{level}｜无原始数据", fontsize=11)
            continue

        df_country["date"] = pd.to_datetime(df_country["date"], errors="coerce")
        df_country = df_country.dropna(subset=["date"]).set_index("date").sort_index()
        try:
            test_series, pred_series = forecast_func(df_country, country, test_size=14)
            if test_series is None or pred_series is None:
                raise ValueError("06 的 forecast_one_country 返回了空序列")
            test_values = np.asarray(test_series, dtype=float)
            pred_values = np.asarray(pred_series, dtype=float)
            if not np.all(np.isfinite(pred_values)):
                raise ValueError("预测结果中存在非有限值")
        except Exception as exc:  # 预测失败时保留面板并给出信息，不中断其他子图
            error_text = str(exc).splitlines()[0][:90]
            failures.append(f"{country}（{level}）：{error_text}")
            ax.text(
                0.5,
                0.5,
                "预测失败\n请查看下方提示",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=13,
                color="#b91c1c",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{country}｜{level}｜预测失败", fontsize=11, color="#b91c1c")
            for spine in ax.spines.values():
                spine.set_color("#fecaca")
            continue

        ax.plot(
            test_series.index,
            test_values,
            label="真实新增病例",
            marker="o",
            markersize=3.2,
            linewidth=1.6,
            color="#2563eb",
        )
        ax.plot(
            test_series.index,
            pred_values,
            label="预测值",
            marker="x",
            markersize=4,
            linewidth=1.6,
            color="#dc2626",
        )
        ax.set_title(
            f"{country}｜{level}｜MAPE={mape:.2f}%" if np.isfinite(mape) else f"{country}｜{level}",
            fontsize=11,
        )
        ax.set_xlabel("日期")
        ax.set_ylabel("新增病例")
        ax.legend(fontsize=9, frameon=False)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(alpha=0.3, linestyle="--")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    for ax in axes_flat[len(samples) :]:
        ax.axis("off")

    fig.suptitle(
        "按 MAPE 误差等级分层随机抽样：真实值 vs Holt-Winters 预测值（测试集最近 14 天）",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    png_bytes = buffer.getvalue()
    try:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        (FIG_DIR / "forecast_4_samples_dynamic.png").write_bytes(png_bytes)
    except OSError:
        pass  # 写文件失败不影响页面展示与下载
    return png_bytes, failures


def _refresh_dynamic_result(
    forecast_func: Any,
    valid_df: pd.DataFrame,
    previous: list[dict] | None = None,
) -> dict:
    samples = _sample_four_tiers(valid_df, previous)
    png_bytes, failures = _dynamic_forecast_figure(forecast_func, samples)
    return {
        "samples": samples,
        "png": png_bytes,
        "failures": failures,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def render_dynamic_forecast() -> None:
    st.header("⑤ 动态预测对比")
    st.markdown(
        "本页面**不改写 06_analysis.py**，而是读取并调用它已有的 `forecast_one_country` 底层预测函数，"
        "按 MAPE 四档（<10% 优秀、10%~30% 良好、30%~100% 较差、≥100% 很差）各随机抽 1 个国家/地区，"
        "现场重算测试集最近 14 天并绘制 2×2 真实值 vs 预测值对比图。每次点击按钮都会重新随机抽样。"
    )

    try:
        forecast_df = load_forecast_raw()
        valid_df = forecast_df[forecast_df["mape_level"].notna()].copy()
        if valid_df.empty:
            raise RuntimeError("05 的预测指标表中没有有效的 MAPE，无法按四档分层抽样。")
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        st.error(str(exc))
        st.info("请先运行 src/05_forecast.py 生成 forecast_mae_result.csv。")
        return

    with st.spinner("正在读取 06_analysis.py 的 forecast_one_country 函数..."):
        try:
            forecast_func = get_forecast_function_from_06()
        except Exception as exc:
            st.error(
                f"06 预测函数加载失败：{exc}\n\n请确认 src/06_analysis.py 存在且包含 "
                "forecast_one_country 函数。"
            )
            return

    if st.button(
        "重新随机分层抽样并生成 2×2 对比图",
        type="primary",
        key="dynamic_refresh_button",
        width="stretch",
    ):
        previous_result = st.session_state.get("dynamic_forecast_result")
        previous_samples = previous_result.get("samples") if isinstance(previous_result, dict) else None
        try:
            with st.spinner("正在重新抽样四国并计算预测，请稍候..."):
                st.session_state["dynamic_forecast_result"] = _refresh_dynamic_result(
                    forecast_func,
                    valid_df,
                    previous=previous_samples,
                )
        except Exception as exc:
            st.error(f"动态预测失败：{exc}")

    if "dynamic_forecast_result" not in st.session_state:
        try:
            with st.spinner("正在分层随机抽取四国并生成对比图..."):
                st.session_state["dynamic_forecast_result"] = _refresh_dynamic_result(
                    forecast_func,
                    valid_df,
                )
        except Exception as exc:
            st.error(f"动态预测失败：{exc}")
            st.info(
                "常见原因：05 尚未运行、MAPE 全为空、测试序列长度不足 14 天，"
                "或 06 中的预测函数发生异常。请先运行 05、06 并查看终端日志。"
            )
            return

    result = st.session_state["dynamic_forecast_result"]
    samples = result.get("samples", [])
    failures = result.get("failures", [])

    st.caption(
        f"本图生成于 {result.get('generated_at', '—')}。"
        " 当前使用的预测逻辑来自 06_analysis.py 的 forecast_one_country；"
        "测试集固定为序列最后 14 天。"
    )

    sample_rows = [
        {
            "误差等级": item.get("level", "—"),
            "国家/地区": item.get("country") or "—（该档无有效样本）",
            "MAPE (%)": round(float(item["mape"]), 4) if np.isfinite(item.get("mape", np.nan)) else np.nan,
        }
        for item in samples
    ]
    st.dataframe(pd.DataFrame(sample_rows), width="stretch", hide_index=True)

    if len(samples) < 4 or any(not item.get("country") for item in samples):
        st.warning(
            "部分误差档没有可用的 MAPE 国家，已用占位面板展示；"
            "这通常说明该档在 05 结果中没有有效样本。"
        )
    if failures:
        st.warning("以下国家预测失败，对应子图已显示失败信息：\n\n- " + "\n- ".join(failures))

    st.image(
        result["png"],
        caption="2×2 分层抽样预测对比图（每次点击上方按钮随机刷新）",
        width="stretch",
    )
    st.download_button(
        "下载当前预测对比图 PNG",
        data=result["png"],
        file_name=f"forecast_4_samples_dynamic_{datetime.now():%Y%m%d_%H%M%S}.png",
        mime="image/png",
        key="dynamic_forecast_download",
        width="stretch",
    )
    st.markdown(
        "**如何解读：** 蓝色为真实新增病例，红色为模型预测值。"
        "MAPE 档位来自 05 对同一国家全序列最后 14 天的批量评估；"
        "本页只是沿用 06 的抽样与预测函数重新绘制，不会改变 05 的预测逻辑或指标。"
        "不同国家的曲线量级可能差异很大，请结合各自纵轴刻度与 MAPE 阅读。"
        "加法趋势模型在低病例序列上可能给出负预测值，图中保留原值以忠实呈现 06 的计算结果。"
    )


# ===================== 页面框架 =====================
def _inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1480px; }
        h1 { letter-spacing: -0.02em; }
        div[data-testid="stMetric"] {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 0.85rem;
            padding: 0.85rem 1rem;
        }
        div[data-testid="stMetricLabel"] p { color: #64748b; font-size: 0.82rem; }
        div[data-testid="stImage"] img { border-radius: 0.45rem; }
        .stTabs [data-baseweb="tab-list"] { gap: 0.35rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> str:
    with st.sidebar:
        st.markdown("## 传染病时空传播分析")
        st.caption("课程设计 · Python + Streamlit")
        st.divider()
        page = st.radio(
            "页面导航",
            PAGES,
            key="navigation_page",
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("**数据与输出状态**")
        status_items = [
            ("01 疫情清洗表", _resolve_covid_path()),
            (
                "02 国家特征表",
                FEATURE_PATH if FEATURE_PATH.exists() else FEATURE_FALLBACK_PATH,
            ),
            ("03 EDA 图片", FIG_DIR / "trend_global.png"),
            ("04 地图底图", DATA_RAW_DIR / "ne_110m_admin_0_countries.geojson"),
            ("05 预测指标表", FORECAST_PATH),
            ("06 统计结果", SUMMARY_STAT_PATH),
        ]
        for label, path in status_items:
            state_icon = "✅" if path.exists() else "⚠️"
            st.markdown(f"{state_icon} {label}")
        st.divider()
        if st.button("清空缓存并重新读取", key="clear_cache_button", width="stretch"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()
        st.caption("根目录：`D:\\covid_analysis`")
        st.caption("执行顺序：01 → 02 → 03 → 04 → 05 → 06 → app.py")
    return page


def main() -> None:
    st.set_page_config(
        page_title="传染病时空传播分析与可视化系统",
        page_icon="🦠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_css()

    page = _render_sidebar()
    st.title("传染病时空传播分析与可视化系统")
    st.caption(
        "基于公开 OWID 新冠数据集与世界银行国家指标｜时序趋势 · 空间扩散 · 影响因素关联 · Holt-Winters 预测评估"
    )
    st.divider()

    try:
        if page == PAGES[0]:
            render_data_preview()
        elif page == PAGES[1]:
            render_eda()
        elif page == PAGES[2]:
            render_map()
        elif page == PAGES[3]:
            render_forecast_summary()
        else:
            render_dynamic_forecast()
    except FileNotFoundError as exc:
        st.error(f"缺少必要文件：{exc}")
        st.info("请按 README 中的顺序运行 01 → 02 → 03 → 04 → 05 → 06，然后刷新本页面。")
    except Exception as exc:  # 页面级兜底，避免整页白屏
        st.error(f"页面运行出错：{exc}")
        with st.expander("查看异常详情"):
            st.exception(exc)


if __name__ == "__main__":
    main()
