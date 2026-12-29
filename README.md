# 传染病时空传播分析与可视化系统 · Streamlit Cloud 部署包

可直接部署到 Streamlit Community Cloud 的最小运行版本，主文件为 `src/app.py`。

**永久在线展示站（静态版）**：<https://dakyns.github.io/covid-spatiotemporal-analysis/>

> 完整的 Streamlit 源码与永久展示站一并保存在 GitHub 仓库中；如果只需要发给老师一个随时可打开的链接，直接使用上面的 GitHub Pages 地址。

## 包含内容

- `src/app.py`：五页交互应用（地图用独立 Plotly HTML iframe 渲染，并提供服务端静态备用图）；
- `src/04_map_plot.py`：世界地图模块；
- `src/06_analysis.py`：原样保留，仅用于读取其中 `forecast_one_country` 函数定义，不执行顶层脚本；
- `data/processed/covid_cleaned.csv.gz`：保留应用预览和动态预测需要的 19 个字段，592,681 行，约 6MB；
- `data/raw/ne_110m_admin_0_countries.geojson`：世界国界底图；
- `output/`：03/04/05/06 已生成的图表和指标结果；
- `assets/fonts/`：Noto Sans CJK SC 中文字体（SIL OFL 1.1），保证 Linux 服务器中文绘图正常；
- `requirements.txt`：部署依赖（不安装 geopandas，静态地图自动使用 Matplotlib 回退）。

## 本地运行

```powershell
cd deploy\streamlit_cloud
python -m pip install -r requirements.txt
streamlit run src\app.py
```

## 部署到 Streamlit Community Cloud

1. 把本目录内容放入一个公开 GitHub 仓库（仓库根目录就是本目录内容）。
2. 打开 https://share.streamlit.io 并用 GitHub 登录。
3. 点击 **Create app / Deploy a public app from GitHub**。
4. 选择仓库、分支，Main file path 填 `src/app.py`，设置 App URL 后点击 **Deploy**。
5. 成功后得到形如 `https://<子域名>.streamlit.app` 的长期公开地址。

Streamlit Community Cloud 的免费公开应用地址会长期保留，但长时间无访问会休眠，再次访问自动唤醒。首次部署或环境重建时需要安装依赖，请等待数分钟。
