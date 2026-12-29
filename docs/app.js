'use strict';

/* =========================================================================
   传染病时空传播分析与可视化系统 · 永久在线展示版
   - EDA 图片与预测序列已经由 Python 脚本生成并随站点发布
   - 数据筛选、分页、世界地图、随机分层抽样和绘图均在浏览器中实时完成
   ========================================================================= */

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

const TAB_IDS = ['data', 'eda', 'map', 'forecast', 'dynamic'];

const state = {
  meta: null,
  forecast: [],
  features: [],
  featureColumns: [],
  latest: [],
  dynamic: null,
  dynamicSamples: null,
  mapData: null,
  mapGeo: null,
  mapDateIndex: 0,
  mapMetric: 'new_cases',
  dataSubtab: 'latest',
  dataFiltered: [],
  forecastFiltered: [],
  forecastUI: { search: '', level: '', validOnly: false, sort: 'mape-asc', page: 1, pageSize: 20 },
  dataUI: {
    latest: { search: '', continent: '', page: 1, pageSize: 20 },
    features: { search: '', continent: '', missingOnly: false, page: 1, pageSize: 20 },
    forecast: { search: '', level: '', validOnly: false, sort: 'mape-asc', page: 1, pageSize: 20 },
  },
};

/* ============================ 通用工具 ============================ */
function escapeHTML(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function toNumber(value) {
  if (value === null || value === undefined || value === '') return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

function formatNumber(value, digits = 2) {
  const n = toNumber(value);
  if (n === null) return '—';
  return n.toLocaleString('zh-CN', { maximumFractionDigits: digits });
}

function formatInt(value) {
  const n = toNumber(value);
  if (n === null) return '—';
  return Math.round(n).toLocaleString('zh-CN');
}

function formatCompactCN(value) {
  const n = toNumber(value);
  if (n === null) return '—';
  if (Math.abs(n) >= 1e8) return `${(n / 1e8).toFixed(2)} 亿`;
  if (Math.abs(n) >= 1e4) return `${(n / 1e4).toFixed(1)} 万`;
  return Math.round(n).toLocaleString('zh-CN');
}

function formatMae(value) {
  const n = toNumber(value);
  if (n === null) return '—';
  if (n !== 0 && Math.abs(n) < 0.0001) return n.toExponential(4);
  return n.toLocaleString('zh-CN', { maximumFractionDigits: 4 });
}

function formatMape(value) {
  const n = toNumber(value);
  if (n === null) return '—';
  return `${n.toLocaleString('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%`;
}

function formatDateCN(dateText) {
  const parts = String(dateText || '').split('-');
  if (parts.length !== 3) return String(dateText || '—');
  return `${parts[0]}年${parts[1]}月${parts[2]}日`;
}

function tierIndexForMape(mape) {
  const n = toNumber(mape);
  if (n === null || n < 0) return null;
  if (n < 10) return 0;
  if (n < 30) return 1;
  if (n < 100) return 2;
  return 3;
}

function tierForMape(mape) {
  const labels = ['<10%（优秀）', '10%~30%（良好）', '30%~100%（较差）', '≥100%（很差）'];
  const idx = tierIndexForMape(mape);
  return idx === null ? '—' : labels[idx];
}

function tierClass(level) {
  if (!level || level === '—') return 'level-none';
  if (level.startsWith('<10')) return 'level-excellent';
  if (level.startsWith('10')) return 'level-good';
  if (level.startsWith('30')) return 'level-poor';
  return 'level-bad';
}

function levelBadge(level) {
  return `<span class="level-badge ${tierClass(level)}">${escapeHTML(level || '—')}</span>`;
}

function parseCSV(text) {
  const rows = [];
  let row = [];
  let field = '';
  let inQuotes = false;
  text = String(text || '').replace(/^\uFEFF/, '');
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      row.push(field);
      field = '';
    } else if (ch === '\n') {
      row.push(field);
      field = '';
      if (row.length > 1 || row[0] !== '') rows.push(row);
      row = [];
    } else if (ch !== '\r') {
      field += ch;
    }
  }
  if (field.length > 0 || row.length > 0) {
    row.push(field);
    if (row.length > 1 || row[0] !== '') rows.push(row);
  }
  if (!rows.length) return [];
  const headers = rows.shift().map((h) => h.replace(/^\uFEFF/, '').trim());
  return rows
    .filter((r) => r.length === headers.length)
    .map((r) => Object.fromEntries(headers.map((h, i) => [h, r[i]])));
}

async function fetchText(url) {
  const response = await fetch(url, { cache: 'no-store' });
  if (!response.ok) throw new Error(`请求失败（${response.status}）：${url}`);
  return response.text();
}

async function fetchJSON(url) {
  const response = await fetch(url, { cache: 'no-store' });
  if (!response.ok) throw new Error(`请求失败（${response.status}）：${url}`);
  return response.json();
}

async function fetchGzipJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`请求失败（${response.status}）：${url}`);
  if (!('DecompressionStream' in window)) {
    throw new Error('当前浏览器不支持 gzip 解压，请使用较新的 Chrome、Edge 或 Firefox。');
  }
  const compressed = await response.arrayBuffer();
  const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'));
  const text = await new Response(stream).text();
  return JSON.parse(text);
}

function csvEscape(value) {
  const str = value === null || value === undefined ? '' : String(value);
  return /[",\r\n]/.test(str) ? `"${str.replaceAll('"', '""')}"` : str;
}

function downloadText(filename, content, mime = 'text/csv;charset=utf-8') {
  const blob = new Blob([`\uFEFF${content}`], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

function toCSV(rows, columns) {
  const header = columns.map((c) => csvEscape(c.label)).join(',');
  const lines = rows.map((row) =>
    columns.map((c) => csvEscape(row[c.key] === null || row[c.key] === undefined ? '' : row[c.key])).join(',')
  );
  return [header, ...lines].join('\r\n');
}

/* ============================ 页面 Tab ============================ */
function activateTab(tab, updateHash = true) {
  if (!TAB_IDS.includes(tab)) tab = 'data';
  $$('.tab-btn').forEach((btn) => {
    const active = btn.dataset.tab === tab;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', active ? 'true' : 'false');
  });
  $$('.tab-panel').forEach((panel) => panel.classList.toggle('active', panel.id === `tab-${tab}`));
  if (updateHash) history.replaceState(null, '', `#${tab}`);
  if (tab === 'map') ensureMapLoaded();
  if (tab === 'dynamic') ensureDynamicInitialized();
}

function setupTabs() {
  $$('.tab-btn').forEach((btn) => btn.addEventListener('click', () => activateTab(btn.dataset.tab)));
  const initial = location.hash.replace('#', '');
  if (TAB_IDS.includes(initial)) activateTab(initial, false);
}

/* ============================ 头部与 EDA ============================ */
function renderHero() {
  const meta = state.meta;
  const stats = [
    { value: formatInt(meta.data_rows), label: '清洗后疫情记录（行）' },
    { value: formatInt(meta.iso_count), label: '国家 / 地区（ISO3）' },
    { value: `${meta.date_min.slice(0, 4)}—${meta.date_max.slice(0, 4)}`, label: `${meta.date_min} 至 ${meta.date_max}` },
    { value: formatCompactCN(meta.peak_value), label: `全球单日报告峰值 · ${meta.peak_date}` },
  ];
  $('#hero-stats').innerHTML = stats
    .map((s) => `<div class="stat"><div class="value">${escapeHTML(s.value)}</div><div class="label">${escapeHTML(s.label)}</div></div>`)
    .join('');
  $('#site-updated').textContent = meta.generated_at || '—';
}

const EDA_ITEMS = [
  {
    file: 'trend_global.png',
    title: '全球新增病例时序趋势',
    sub: '浅色为原始日值，深蓝线为 7 日移动平均，红点为全球单日报告峰值。',
    interp: '全球报告病例在 2022 年初与 2022 年末出现两次明显高峰，2023 年后显著回落。原始日值保留了周末/集中上报造成的锯齿状波动，因此趋势判断以 7 日移动平均为主；2024 年后上报国家减少，序列尾部的低值应结合报告覆盖情况谨慎解读。',
  },
  {
    file: 'trend_top_countries.png',
    title: '重点国家新增病例趋势',
    sub: '按 2020—2026 年累计报告新增病例选取前 6 个国家，绘制 7 日移动平均。',
    interp: '美国、中国、印度、法国、德国、巴西的累计报告病例居前，但高峰时间和波形差异明显：中国在 2022 年末出现一次极高的集中报告峰值，印度在 2021 年德尔塔波峰突出。国家间曲线高度受检测策略、报告口径和人口规模影响，不能只凭曲线高度直接比较疫情严重程度。',
  },
  {
    file: 'calendar_heatmap.png',
    title: '全球每日新增病例日历热力图',
    sub: '横轴为周、纵轴为星期，颜色为 log10(日新增 + 1)，灰色表示无日期覆盖。',
    interp: '日历热力图把 2020—2026 年放在同一条时间轴上，可以直观看到 2022 年颜色最深、报告最密集，2023 年后迅速变浅。同一周内不同星期的颜色差异，提示周末与周中上报节奏不同，这也是原始新增曲线存在周期性的原因之一。',
  },
  {
    file: 'corr_heatmap.png',
    title: '特征相关性热力图',
    sub: '国家横截面上的 Spearman 秩相关；各格采用成对完整观测，样本量略有差异。',
    interp: '左图展示疫情指标与社会、医疗、气候特征的相关系数，右图按与每百万人累计病例的相关性排序。人均 GDP、人类发展指数、预期寿命、病床数等呈正相关，反映了检测能力、报告体系与老龄化等结构性差异；极端贫困率、高温天数等呈负相关。相关不等于因果，也不能据此推断个体风险。',
  },
  {
    file: 'scatter_social_indicators.png',
    title: '病例与社会指标散点图',
    sub: '每百万人累计病例分别对人口密度、人均 GDP、病床数、年均气温作图，双对数坐标并附拟合线。',
    interp: '散点图显示每百万人累计病例与人均 GDP、病床数存在较明显的正向单调关系，与人口密度的关系较弱，与年均气温呈负向关系。橙色拟合线仅是对数坐标下的探索性趋势；国家点之间的差异还受到检测规模、年龄结构、疫苗接种和报告制度等未纳入变量的影响。',
  },
];

function renderEdaGallery() {
  $('#eda-gallery').innerHTML = EDA_ITEMS.map((item) => {
    const src = `assets/figures/${item.file}`;
    return `
      <article class="card eda-card" id="eda-${escapeHTML(item.file.replace('.png', ''))}">
        <div class="eda-card-head">
          <div>
            <h3>${escapeHTML(item.title)}</h3>
            <div class="sub">${escapeHTML(item.sub)}</div>
          </div>
          <div class="eda-actions">
            <a class="btn secondary" href="${src}" target="_blank" rel="noopener">查看原图</a>
            <a class="btn secondary" href="${src}" download>下载 PNG</a>
          </div>
        </div>
        <img class="eda-image" src="${src}" alt="${escapeHTML(item.title)}" loading="lazy">
        <p class="interp"><strong>解读：</strong>${escapeHTML(item.interp)}</p>
      </article>`;
  }).join('');
}

/* ============================ 数据预览 ============================ */
const FEATURE_LABELS = {
  iso_code: 'ISO3',
  country: '国家/地区',
  continent: '大洲',
  wb_base_year: '世行基准年',
  population: '人口',
  pop_density: '人口密度',
  gdp_per_capita: '人均GDP（美元）',
  hospital_bed: '每千人病床',
  median_age: '中位年龄',
  life_expectancy: '预期寿命',
  diabetes_prevalence: '糖尿病患病率（%）',
  handwashing_facilities: '洗手设施普及率（%）',
  extreme_poverty: '极端贫困率（%）',
  human_development_index: '人类发展指数',
  avg_temp_c: '年均气温（°C）',
  precipitation_mm: '年降水量（mm）',
  humidity_pct: '相对湿度（%）',
  hot_days_30d: '高温天数（≥30°C）',
  feature_missing_count: '缺失特征数',
};

const FEATURE_INT = new Set(['wb_base_year', 'population', 'feature_missing_count']);
const FEATURE_DEC1 = new Set(['pop_density', 'gdp_per_capita', 'avg_temp_c', 'precipitation_mm']);
const FEATURE_DEC2 = new Set(['hospital_bed', 'diabetes_prevalence', 'handwashing_facilities', 'extreme_poverty', 'humidity_pct']);
const FEATURE_DEC3 = new Set(['median_age', 'life_expectancy', 'human_development_index', 'hot_days_30d']);

const LATEST_COLUMNS = [
  { key: 'country', label: '国家/地区' },
  { key: 'iso_code', label: 'ISO3' },
  { key: 'continent', label: '大洲' },
  { key: 'date', label: '最近记录日期' },
  { key: 'total_cases', label: '累计病例', numeric: true, digits: 0 },
  { key: 'new_cases', label: '新增病例', numeric: true, digits: 2 },
  { key: 'new_cases_smoothed', label: '7日均值', numeric: true, digits: 2 },
  { key: 'total_deaths', label: '累计死亡', numeric: true, digits: 0 },
  { key: 'new_deaths', label: '新增死亡', numeric: true, digits: 2 },
  { key: 'population', label: '人口', numeric: true, digits: 0 },
  { key: 'population_density', label: '人口密度', numeric: true, digits: 1 },
  { key: 'gdp_per_capita', label: '人均GDP', numeric: true, digits: 0 },
  { key: 'hospital_beds_per_thousand', label: '每千人病床', numeric: true, digits: 2 },
];

const FORECAST_COLUMNS = [
  { key: 'country', label: '国家/地区' },
  { key: 'mae', label: 'MAE', numeric: true, render: (row) => escapeHTML(formatMae(row.mae)) },
  { key: 'mape', label: 'MAPE (%)', numeric: true, render: (row) => escapeHTML(formatMape(row.mape)) },
  { key: 'level', label: 'MAPE 等级', render: (row) => levelBadge(row.level) },
];

function featureColumns() {
  return state.featureColumns.map((key) => {
    const def = { key, label: FEATURE_LABELS[key] || key };
    if (FEATURE_INT.has(key)) { def.numeric = true; def.digits = 0; }
    else if (FEATURE_DEC1.has(key)) { def.numeric = true; def.digits = 1; }
    else if (FEATURE_DEC2.has(key)) { def.numeric = true; def.digits = 2; }
    else if (FEATURE_DEC3.has(key)) { def.numeric = true; def.digits = 3; }
    return def;
  });
}

function currentDataColumns() {
  if (state.dataSubtab === 'latest') return LATEST_COLUMNS;
  if (state.dataSubtab === 'features') return featureColumns();
  return FORECAST_COLUMNS;
}

function formatCell(def, row) {
  if (def.render) return def.render(row);
  const value = row[def.key];
  if (value === null || value === undefined || value === '') return '—';
  if (def.numeric) return escapeHTML(formatNumber(value, def.digits ?? 2));
  return escapeHTML(String(value));
}

function tableHTML(rows, columns, emptyText = '没有符合条件的数据') {
  if (!rows.length) return `<div class="empty-state">${escapeHTML(emptyText)}</div>`;
  return `
    <table>
      <thead><tr>${columns.map((c) => `<th class="${c.numeric ? 'num' : ''}">${escapeHTML(c.label)}</th>`).join('')}</tr></thead>
      <tbody>
        ${rows.map((row) => `<tr>${columns.map((c) => `<td class="${c.numeric ? 'num' : ''}${c.key === 'level' ? ' badge-cell' : ''}">${formatCell(c, row)}</td>`).join('')}</tr>`).join('')}
      </tbody>
    </table>`;
}

function pagerHTML(total, ui) {
  const pages = Math.max(1, Math.ceil(total / ui.pageSize));
  ui.page = Math.min(Math.max(1, ui.page), pages);
  return `
    <button type="button" data-page-delta="-1" ${ui.page <= 1 ? 'disabled' : ''}>上一页</button>
    <span class="page-info">第 ${ui.page} / ${pages} 页 · 共 ${formatInt(total)} 行</span>
    <button type="button" data-page-delta="1" ${ui.page >= pages ? 'disabled' : ''}>下一页</button>`;
}

function bindPager(container, renderFunction) {
  $$('button[data-page-delta]', container).forEach((button) => {
    button.addEventListener('click', () => {
      const ui = renderFunction.ui;
      ui.page += Number(button.dataset.pageDelta);
      renderFunction.callback();
    });
  });
}

function pageRows(rows, ui) {
  const start = (ui.page - 1) * ui.pageSize;
  return rows.slice(start, start + ui.pageSize);
}

function sortForecast(rows, sort) {
  const [key, direction] = sort.split('-');
  return rows.slice().sort((a, b) => {
    const av = a[key];
    const bv = b[key];
    if (av === null && bv === null) return 0;
    if (av === null) return 1;
    if (bv === null) return -1;
    return direction === 'asc' ? av - bv : bv - av;
  });
}

function optionList(items, selected) {
  return items.map((item) => {
    const value = typeof item === 'string' ? item : item.value;
    const label = typeof item === 'string' ? item : item.label;
    return `<option value="${escapeHTML(value)}" ${String(value) === String(selected) ? 'selected' : ''}>${escapeHTML(label)}</option>`;
  }).join('');
}

function searchableFields(record) {
  return `${record.country || ''} ${record.iso_code || record.country_code || ''}`;
}

function renderDataControls() {
  const tab = state.dataSubtab;
  const cfg = state.dataUI[tab];
  const continents = [...new Set(state.latest.map((r) => r.continent).filter(Boolean))].sort();
  let html = '';
  if (tab === 'latest' || tab === 'features') {
    html += `<div class="control"><label for="data-search">搜索国家 / ISO3 代码</label><input id="data-search" type="search" placeholder="例如 China 或 CHN" value="${escapeHTML(cfg.search)}"></div>`;
    html += `<div class="control"><label for="data-continent">大洲筛选</label><select id="data-continent">${optionList([{ value: '', label: '全部大洲' }, ...continents.map((c) => ({ value: c, label: c }))], cfg.continent)}</select></div>`;
    if (tab === 'features') {
      html += `<div class="control"><label>过滤</label><div class="checkbox-line"><input id="data-missing" type="checkbox" ${cfg.missingOnly ? 'checked' : ''}><label for="data-missing">仅显示存在缺失特征的国家</label></div></div>`;
    }
  } else {
    html += `<div class="control"><label for="data-search">搜索国家/地区</label><input id="data-search" type="search" placeholder="例如 Japan" value="${escapeHTML(cfg.search)}"></div>`;
    html += `<div class="control"><label for="data-level">MAPE 等级</label><select id="data-level">${optionList([{ value: '', label: '全部等级' }, ...(state.meta?.tier_labels || [])], cfg.level)}</select></div>`;
    html += `<div class="control"><label>过滤</label><div class="checkbox-line"><input id="data-valid" type="checkbox" ${cfg.validOnly ? 'checked' : ''}><label for="data-valid">仅显示 MAPE 有效</label></div></div>`;
    html += `<div class="control"><label for="data-sort">排序</label><select id="data-sort">${optionList([
      { value: 'mape-asc', label: 'MAPE 升序' },
      { value: 'mape-desc', label: 'MAPE 降序' },
      { value: 'mae-asc', label: 'MAE 升序' },
      { value: 'mae-desc', label: 'MAE 降序' },
    ], cfg.sort)}</select></div>`;
  }
  html += `<div class="control"><label for="data-size">每页行数</label><select id="data-size">${optionList([
    { value: '20', label: '20 行' },
    { value: '50', label: '50 行' },
    { value: '100', label: '100 行' },
  ], String(cfg.pageSize))}</select></div>`;
  $('#data-controls').innerHTML = html;

  const search = $('#data-search');
  if (search) search.addEventListener('input', (event) => {
    cfg.search = event.target.value.trim();
    cfg.page = 1;
    renderDataTable();
  });
  const continent = $('#data-continent');
  if (continent) continent.addEventListener('change', (event) => {
    cfg.continent = event.target.value;
    cfg.page = 1;
    renderDataTable();
  });
  const missing = $('#data-missing');
  if (missing) missing.addEventListener('change', (event) => {
    cfg.missingOnly = event.target.checked;
    cfg.page = 1;
    renderDataTable();
  });
  const level = $('#data-level');
  if (level) level.addEventListener('change', (event) => {
    cfg.level = event.target.value;
    cfg.page = 1;
    renderDataTable();
  });
  const valid = $('#data-valid');
  if (valid) valid.addEventListener('change', (event) => {
    cfg.validOnly = event.target.checked;
    cfg.page = 1;
    renderDataTable();
  });
  const sort = $('#data-sort');
  if (sort) sort.addEventListener('change', (event) => {
    cfg.sort = event.target.value;
    cfg.page = 1;
    renderDataTable();
  });
  const size = $('#data-size');
  if (size) size.addEventListener('change', (event) => {
    cfg.pageSize = Number(event.target.value);
    cfg.page = 1;
    renderDataTable();
  });
}

function renderDataTable() {
  const tab = state.dataSubtab;
  const cfg = state.dataUI[tab];
  let rows;
  if (tab === 'latest') {
    rows = state.latest.filter((row) => {
      const matchSearch = !cfg.search || searchableFields(row).toLowerCase().includes(cfg.search.toLowerCase());
      const matchContinent = !cfg.continent || row.continent === cfg.continent;
      return matchSearch && matchContinent;
    });
  } else if (tab === 'features') {
    rows = state.features.filter((row) => {
      const matchSearch = !cfg.search || searchableFields(row).toLowerCase().includes(cfg.search.toLowerCase());
      const matchContinent = !cfg.continent || row.continent === cfg.continent;
      const matchMissing = !cfg.missingOnly || Number(row.feature_missing_count) > 0;
      return matchSearch && matchContinent && matchMissing;
    });
  } else {
    rows = state.forecast.filter((row) => {
      const matchSearch = !cfg.search || row.country.toLowerCase().includes(cfg.search.toLowerCase());
      const matchLevel = !cfg.level || row.level === cfg.level;
      const matchValid = !cfg.validOnly || row.mape !== null;
      return matchSearch && matchLevel && matchValid;
    });
    rows = sortForecast(rows, cfg.sort);
  }
  state.dataFiltered = rows;
  const columns = currentDataColumns();
  const pages = Math.max(1, Math.ceil(rows.length / cfg.pageSize));
  cfg.page = Math.min(Math.max(1, cfg.page), pages);
  const current = pageRows(rows, cfg);
  $('#data-table').innerHTML = tableHTML(current, columns, '没有符合当前筛选条件的数据。');
  $('#data-pager').innerHTML = rows.length ? pagerHTML(rows.length, cfg) : '';
  const pager = $('#data-pager');
  $$('button[data-page-delta]', pager).forEach((button) => {
    button.addEventListener('click', () => {
      cfg.page += Number(button.dataset.pageDelta);
      renderDataTable();
    });
  });
  $('#data-download-current').disabled = rows.length === 0;
}

function setupDataPreview() {
  $$('#data-subtabs .subtab').forEach((button) => {
    button.addEventListener('click', () => {
      state.dataSubtab = button.dataset.subtab;
      $$('#data-subtabs .subtab').forEach((b) => b.classList.toggle('active', b === button));
      renderDataControls();
      renderDataTable();
    });
  });
  $('#data-download-current').addEventListener('click', () => {
    if (!state.dataFiltered.length) return;
    downloadText(
      `covid_data_${state.dataSubtab}_filtered.csv`,
      toCSV(state.dataFiltered, currentDataColumns()),
    );
  });
  renderDataControls();
  renderDataTable();
}

/* ============================ 预测指标 ============================ */
function renderForecastSummary() {
  const meta = state.meta;
  const maeValues = state.forecast.map((r) => r.mae).filter((v) => v !== null);
  const mapeValues = state.forecast.map((r) => r.mape).filter((v) => v !== null);
  const mapeSorted = mapeValues.slice().sort((a, b) => a - b);
  const mapeMedian = mapeSorted.length
    ? (mapeSorted[Math.floor((mapeSorted.length - 1) / 2)] + mapeSorted[Math.ceil((mapeSorted.length - 1) / 2)]) / 2
    : null;
  const mapeMean = mapeValues.length ? mapeValues.reduce((s, v) => s + v, 0) / mapeValues.length : null;
  const stats = [
    { label: '预测国家 / 地区', value: formatInt(meta.forecast_rows), sub: '05 脚本输出' },
    { label: 'MAE 有效国家', value: formatInt(maeValues.length), sub: '平均绝对误差' },
    { label: 'MAPE 有效国家', value: formatInt(mapeValues.length), sub: '测试期有新发病例' },
    { label: 'MAPE 中位数', value: mapeMedian === null ? '—' : `${mapeMedian.toFixed(2)}%`, sub: `均值 ${mapeMean === null ? '—' : mapeMean.toFixed(2) + '%'}` },
  ];
  $('#forecast-stats').innerHTML = stats
    .map((s) => `<div class="kpi"><div class="label">${escapeHTML(s.label)}</div><div class="value">${escapeHTML(s.value)}</div><div class="sub">${escapeHTML(s.sub)}</div></div>`)
    .join('');

  const colors = ['#16a34a', '#2563eb', '#ea580c', '#dc2626'];
  const counts = meta.tier_labels.map((label) => Number(meta.tier_counts[label] || 0));
  const maxCount = Math.max(...counts, 1);
  $('#forecast-tier-bars').innerHTML = meta.tier_labels
    .map((label, index) => `
      <div class="tier-row">
        <div>${escapeHTML(label)}</div>
        <div class="tier-track"><div class="tier-fill" style="width:${Math.max(3, (counts[index] / maxCount) * 100)}%;background:${colors[index]}"></div></div>
        <div class="tier-count">${formatInt(counts[index])} 国</div>
      </div>`)
    .join('');
}

function renderForecastControls() {
  const ui = state.forecastUI;
  $('#forecast-controls').innerHTML = `
    <div class="control"><label for="f-search">搜索国家/地区</label><input id="f-search" type="search" placeholder="例如 United States" value="${escapeHTML(ui.search)}"></div>
    <div class="control"><label for="f-level">MAPE 等级</label><select id="f-level">${optionList([{ value: '', label: '全部等级' }, ...(state.meta?.tier_labels || [])], ui.level)}</select></div>
    <div class="control"><label>过滤</label><div class="checkbox-line"><input id="f-valid" type="checkbox" ${ui.validOnly ? 'checked' : ''}><label for="f-valid">仅显示 MAPE 有效</label></div></div>
    <div class="control"><label for="f-sort">排序方式</label><select id="f-sort">${optionList([
      { value: 'mape-asc', label: 'MAPE 升序（误差由小到大）' },
      { value: 'mape-desc', label: 'MAPE 降序' },
      { value: 'mae-asc', label: 'MAE 升序' },
      { value: 'mae-desc', label: 'MAE 降序' },
    ], ui.sort)}</select></div>
    <div class="control"><label for="f-size">每页行数</label><select id="f-size">${optionList([{ value: '20', label: '20 行' }, { value: '50', label: '50 行' }, { value: '100', label: '100 行' }], String(ui.pageSize))}</select></div>`;
  const bind = (id, eventName, handler) => {
    const el = $(id);
    if (el) el.addEventListener(eventName, handler);
  };
  bind('#f-search', 'input', (event) => { ui.search = event.target.value.trim(); ui.page = 1; renderForecastTable(); });
  bind('#f-level', 'change', (event) => { ui.level = event.target.value; ui.page = 1; renderForecastTable(); });
  bind('#f-valid', 'change', (event) => { ui.validOnly = event.target.checked; ui.page = 1; renderForecastTable(); });
  bind('#f-sort', 'change', (event) => { ui.sort = event.target.value; ui.page = 1; renderForecastTable(); });
  bind('#f-size', 'change', (event) => { ui.pageSize = Number(event.target.value); ui.page = 1; renderForecastTable(); });
}

function renderForecastTable() {
  const ui = state.forecastUI;
  let rows = state.forecast.filter((row) => {
    const matchSearch = !ui.search || row.country.toLowerCase().includes(ui.search.toLowerCase());
    const matchLevel = !ui.level || row.level === ui.level;
    const matchValid = !ui.validOnly || row.mape !== null;
    return matchSearch && matchLevel && matchValid;
  });
  rows = sortForecast(rows, ui.sort);
  state.forecastFiltered = rows;
  const pages = Math.max(1, Math.ceil(rows.length / ui.pageSize));
  ui.page = Math.min(Math.max(1, ui.page), pages);
  $('#forecast-table').innerHTML = tableHTML(pageRows(rows, ui), FORECAST_COLUMNS, '没有符合当前筛选条件的预测记录。');
  $('#forecast-pager').innerHTML = rows.length ? pagerHTML(rows.length, ui) : '';
  $$('button[data-page-delta]', $('#forecast-pager')).forEach((button) => {
    button.addEventListener('click', () => {
      ui.page += Number(button.dataset.pageDelta);
      renderForecastTable();
    });
  });
}

function setupForecastPage() {
  renderForecastSummary();
  renderForecastControls();
  renderForecastTable();
  $('#forecast-download').addEventListener('click', () => {
    if (!state.forecastFiltered.length) return;
    downloadText('forecast_mae_filtered.csv', toCSV(state.forecastFiltered, FORECAST_COLUMNS));
  });
}

/* ============================ 世界地图 ============================ */
const MAP_PLOT_CONFIG = {
  displaylogo: false,
  responsive: true,
  scrollZoom: false,
  modeBarButtonsToRemove: ['lasso2d', 'select2d'],
};

const MAP_COLORS = [
  '#eff6ff', '#fff7bc', '#fee391', '#fec44f', '#fe9929',
  '#ec7014', '#cc4c02', '#993404', '#662506',
];

function renderMapFallback() {
  const files = [
    ['world_new_cases_2020-12-31.png', '2020-12-31'],
    ['world_new_cases_2021-12-31.png', '2021-12-31'],
    ['world_new_cases_2022-01-30.png', '2022-01-30 · 全球报告峰值日'],
    ['world_new_cases_2022-12-23.png', '2022-12-23'],
    ['world_new_cases_2023-12-31.png', '2023-12-31'],
    ['world_new_cases_2024-12-31.png', '2024-12-31'],
    ['world_new_cases_2026-12-01.png', '2026-12-01'],
  ];
  $('#map-fallback-gallery').innerHTML = files.map(([file, label]) => `
    <figure class="gallery-item">
      <img src="assets/figures/${file}" alt="静态世界疫情地图 ${escapeHTML(label)}" loading="lazy">
      <figcaption><span>${escapeHTML(label)}</span><a href="assets/figures/${file}" target="_blank" rel="noopener">查看 / 下载</a></figcaption>
    </figure>`).join('');
}

async function ensureMapLoaded() {
  if (state.mapData) return;
  const status = $('#map-status');
  try {
    status.textContent = '正在加载世界地图数据（约 1 MB）…';
    status.classList.remove('error');
    const [mapData, geojson] = await Promise.all([
      fetchGzipJSON('data/map_data.json.gz'),
      fetchJSON('assets/world.geojson'),
    ]);
    state.mapData = mapData;
    state.mapGeo = geojson;
    state.mapDateIndex = Math.max(0, mapData.dates.indexOf(state.meta?.peak_date || ''));
    state.mapMetric = 'new_cases';
    initMapControls();
    status.textContent = '';
    updateMap();
  } catch (error) {
    status.textContent = `交互地图加载失败：${error.message}。可以查看下方静态地图备用。`;
    status.classList.add('error');
    console.error(error);
  }
}

function initMapControls() {
  const data = state.mapData;
  const slider = $('#map-date');
  slider.min = '0';
  slider.max = String(data.dates.length - 1);
  slider.value = String(state.mapDateIndex);
  slider.disabled = false;
  $('#map-date-min').textContent = data.dates[0];
  $('#map-date-max').textContent = data.dates[data.dates.length - 1];
  $('#map-date-label').textContent = data.dates[state.mapDateIndex];

  const dateLabels = {
    '2020-12-31': '2020 年末',
    '2021-12-31': '2021 年末',
    '2022-01-30': '全球峰值日',
    '2022-12-23': '2022 年末',
    '2023-12-31': '2023 年末',
    '2024-12-31': '2024 年末',
    '2026-12-01': '数据末期',
  };
  $('#map-presets').innerHTML = (state.meta?.map_presets || []).map((date) => {
    const idx = data.dates.indexOf(date);
    if (idx < 0) return '';
    return `<button type="button" class="preset-btn" data-map-date="${date}">${escapeHTML(dateLabels[date] || date)}（${date}）</button>`;
  }).join('');

  slider.addEventListener('input', (event) => {
    state.mapDateIndex = Number(event.target.value);
    $('#map-date-label').textContent = data.dates[state.mapDateIndex];
  });
  slider.addEventListener('change', (event) => {
    state.mapDateIndex = Number(event.target.value);
    updateMap();
  });
  $$('#map-presets [data-map-date]').forEach((button) => {
    button.addEventListener('click', () => {
      const idx = data.dates.indexOf(button.dataset.mapDate);
      if (idx < 0) return;
      state.mapDateIndex = idx;
      slider.value = String(idx);
      $('#map-date-label').textContent = data.dates[idx];
      updateMap();
    });
  });
  $$('#map-metric-buttons [data-map-metric]').forEach((button) => {
    button.addEventListener('click', () => {
      state.mapMetric = button.dataset.mapMetric;
      $$('#map-metric-buttons [data-map-metric]').forEach((b) => b.classList.toggle('active', b === button));
      updateMap();
    });
  });
}

function updateMap() {
  if (!state.mapData) return;
  if (!window.Plotly) {
    const status = $('#map-status');
    status.textContent = 'Plotly 图形库未加载，请查看下方静态地图备用。';
    status.classList.add('error');
    return;
  }
  const data = state.mapData;
  const idx = state.mapDateIndex;
  const n = data.iso_codes.length;
  const metric = state.mapMetric;
  const values = data.iso_codes.map((_, j) => data[metric][idx * n + j]);
  const z = values.map((v) => (v === null ? null : Math.log10(Math.max(0, v) + 1)));
  const customdata = values.map((v, j) => [v, data.countries[j]]);
  const maxValue = values.reduce((m, v) => (v !== null && v > m ? v : m), 0);
  const zmax = Math.max(7, Math.ceil(Math.log10(maxValue + 1)));
  const tickvals = Array.from({ length: Math.floor(zmax) + 1 }, (_, i) => i);
  const ticktext = tickvals.map((t) => (t === 0 ? '0' : formatCompactCN(10 ** t - 1)));

  const trace = {
    type: 'choropleth',
    locations: data.iso_codes,
    z,
    customdata,
    geojson: state.mapGeo,
    featureidkey: 'properties.iso_code',
    locationmode: 'ISO-3',
    colorscale: [
      [0, '#eff6ff'], [0.143, '#fff7bc'], [0.286, '#fee391'], [0.429, '#fec44f'],
      [0.571, '#fe9929'], [0.714, '#ec7014'], [0.857, '#cc4c02'], [1, '#662506'],
    ],
    zmin: 0,
    zmax,
    marker: { line: { width: 0.35, color: '#ffffff' } },
    colorbar: {
      title: { text: '新增病例（对数刻度）', side: 'right', font: { size: 12 } },
      tickvals,
      ticktext,
      thickness: 14,
      len: 0.68,
      outlinewidth: 0,
      x: 1.0,
    },
    hovertemplate: '<b>%{customdata[1]}（%{location}）</b><br>新增病例：%{customdata[0]:,.0f}<extra></extra>',
  };
  const metricLabel = metric === 'new_cases' ? '当日新增病例' : '7 日移动平均新增病例';
  const layout = {
    title: {
      text: `<b>全球新增新冠病例空间分布 · ${data.dates[idx]}</b><br><span style="font-size:12px;color:#64748b">指标：${metricLabel}｜颜色为 log10(新增病例 + 1) 映射；灰色为无数据或底图未覆盖地区</span>`,
      x: 0.01,
      xanchor: 'left',
      font: { size: 18, color: '#0f172a' },
    },
    autosize: true,
    margin: { l: 0, r: 0, t: 82, b: 8 },
    paper_bgcolor: '#ffffff',
    showlegend: false,
    geo: {
      projection: { type: 'natural earth' },
      showframe: false,
      showcoastlines: true,
      coastlinecolor: '#ffffff',
      coastlinewidth: 0.6,
      showland: true,
      landcolor: '#cbd5e1',
      showcountries: true,
      countrycolor: '#ffffff',
      countrywidth: 0.5,
      showocean: true,
      oceancolor: '#f8fafc',
      bgcolor: '#f8fafc',
      lataxis: { range: [-58, 85] },
      lonaxis: { range: [-180, 180] },
    },
  };
  const config = { ...MAP_PLOT_CONFIG, toImageButtonOptions: { format: 'png', filename: `world_covid_map_${data.dates[idx]}_${metric}`, scale: 2 } };
  Plotly.react('map-chart', [trace], layout, config);

  const validCount = values.filter((v) => v !== null).length;
  const positiveCount = values.filter((v) => v !== null && v > 0).length;
  const total = values.reduce((sum, v) => sum + (v !== null ? v : 0), 0);
  const top = values.map((v, j) => ({ value: v, country: data.countries[j] }))
    .filter((item) => item.value > 0)
    .sort((a, b) => b.value - a.value)
    .slice(0, 5);
  const label = metric === 'new_cases' ? '当日合计' : '7 日均值合计';
  $('#map-stats').innerHTML = [
    { label: '所选日期', value: data.dates[idx], sub: formatDateCN(data.dates[idx]) },
    { label: '有数据国家/地区', value: formatInt(validCount), sub: `共 ${n} 个 ISO3` },
    { label, value: `${formatCompactCN(total)} 例`, sub: metric === 'new_cases' ? '当日新增' : '7 日移动平均' },
    { label: '报告新增 > 0', value: formatInt(positiveCount), sub: '国家/地区个数' },
  ].map((s) => `<div class="kpi"><div class="label">${escapeHTML(s.label)}</div><div class="value">${escapeHTML(s.value)}</div><div class="sub">${escapeHTML(s.sub)}</div></div>`).join('');

  const interp = $('#map-interpretation');
  if (!positiveCount) {
    interp.textContent = `${formatDateCN(data.dates[idx])} 所有国家的新增病例均为 0 或缺失，地图暂时没有可比信号。建议切换日期，或改用 7 日移动平均。`;
  } else {
    const topText = top.map((item) => `${item.country}（${formatCompactCN(item.value)} 例）`).join('、');
    interp.textContent = `${formatDateCN(data.dates[idx])} 共 ${validCount} 个国家/地区有报告，新增合计约 ${formatCompactCN(total)} 例；报告病例最多的为 ${topText}。颜色越深表示数量级越高；灰色表示该日无数据，或 110m 底图未覆盖的小型岛国/地区。单日数据受周末与集中上报影响，可切换到 7 日移动平均观察更稳定的空间格局。`;
  }
}

/* ============================ 动态预测对比 ============================ */
function ensureDynamicInitialized() {
  if (!state.dynamic) return;
  if (!state.dynamicSamples) drawDynamicSamples();
}

function drawDynamicSamples() {
  const data = state.dynamic;
  if (!data) return;
  const previousCountries = new Set(
    (state.dynamicSamples || []).map((s) => (s.item ? s.item.country : '')).filter(Boolean)
  );
  const samples = data.tiers.map((tier) => {
    const group = data.items[tier] || [];
    let options = group;
    if (group.length > 1) {
      const alternatives = group.filter((item) => !previousCountries.has(item.country));
      if (alternatives.length) options = alternatives;
    }
    const item = options.length ? options[Math.floor(Math.random() * options.length)] : null;
    return { tier, item };
  });
  state.dynamicSamples = samples;
  renderDynamicTable(samples);
  renderDynamicCharts(samples);
  $('#dynamic-timestamp').textContent = `浏览器抽样时间：${new Date().toLocaleString('zh-CN', { hour12: false })}；预测数值由 06 的同一 Holt-Winters 函数预计算。`;
}

function renderDynamicTable(samples) {
  const rows = samples.map((sample) => `
    <tr>
      <td>${escapeHTML(sample.tier)}</td>
      <td>${sample.item ? escapeHTML(sample.item.country) : '—（该档暂无有效样本）'}</td>
      <td class="num">${sample.item ? escapeHTML(formatMape(sample.item.mape)) : '—'}</td>
    </tr>`).join('');
  $('#dynamic-table').innerHTML = `
    <table>
      <thead><tr><th>误差等级</th><th>国家/地区</th><th class="num">MAPE (%)</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

function renderDynamicCharts(samples) {
  const grid = $('#dynamic-grid');
  grid.innerHTML = '';
  const panels = samples.map((sample) => {
    const panel = document.createElement('article');
    panel.className = 'dynamic-panel';
    const title = document.createElement('h3');
    if (sample.item) {
      title.innerHTML = `${escapeHTML(sample.item.country)} · <span class="level">${escapeHTML(sample.tier)}</span> · MAPE ${escapeHTML(formatMape(sample.item.mape))}`;
    } else {
      title.textContent = `${sample.tier} · 暂无有效样本`;
    }
    panel.appendChild(title);
    const chart = document.createElement('div');
    chart.className = 'dynamic-chart';
    panel.appendChild(chart);
    grid.appendChild(panel);
    return { sample, chart };
  });

  if (!window.Plotly) {
    panels.forEach(({ chart }) => { chart.innerHTML = '<div class="dynamic-empty dynamic-fail">Plotly 图形库未加载。</div>'; });
    return;
  }
  panels.forEach(({ sample, chart }) => {
    if (!sample.item) {
      chart.innerHTML = '<div class="dynamic-empty">该误差档在 05 结果中没有有效 MAPE 国家。</div>';
      return;
    }
    const item = sample.item;
    const traces = [
      {
        x: item.dates,
        y: item.actual,
        type: 'scatter',
        mode: 'lines+markers',
        name: '真实新增病例',
        line: { color: '#2563eb', width: 1.8 },
        marker: { size: 4, color: '#2563eb' },
        hovertemplate: '%{x}<br>真实：%{y:,.2f}<extra></extra>',
      },
      {
        x: item.dates,
        y: item.pred,
        type: 'scatter',
        mode: 'lines+markers',
        name: '预测值',
        line: { color: '#dc2626', width: 1.8 },
        marker: { size: 4, symbol: 'x', color: '#dc2626' },
        hovertemplate: '%{x}<br>预测：%{y:,.2f}<extra></extra>',
      },
    ];
    const layout = {
      margin: { l: 48, r: 12, t: 8, b: 46 },
      paper_bgcolor: '#ffffff',
      plot_bgcolor: '#ffffff',
      showlegend: true,
      legend: { orientation: 'h', x: 0, y: 1.14, font: { size: 10 }, bgcolor: 'rgba(0,0,0,0)' },
      font: { family: '"Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif', size: 10, color: '#334155' },
      hovermode: 'x unified',
      xaxis: { tickangle: -30, tickfont: { size: 9 }, automargin: true, showgrid: false, linecolor: '#cbd5e1' },
      yaxis: { title: { text: '新增病例', font: { size: 10 } }, tickfont: { size: 9 }, gridcolor: '#eef2f7', zeroline: true, zerolinecolor: '#cbd5e1' },
    };
    Plotly.newPlot(chart, traces, layout, {
      displaylogo: false,
      responsive: true,
      toImageButtonOptions: { format: 'png', filename: `forecast_${item.country}`, scale: 2 },
      modeBarButtonsToRemove: ['lasso2d', 'select2d'],
    });
  });
}

/* ============================ 初始化 ============================ */
async function init() {
  renderEdaGallery();
  renderMapFallback();
  setupTabs();
  try {
    const [meta, forecastText, featureText, latest, dynamic] = await Promise.all([
      fetchJSON('data/site_meta.json'),
      fetchText('data/forecast_mae_result.csv'),
      fetchText('data/country_feature.csv'),
      fetchJSON('data/latest_snapshot.json'),
      fetchJSON('data/forecast_samples.json'),
    ]);
    state.meta = meta;
    state.features = parseCSV(featureText);
    state.featureColumns = Object.keys(state.features[0] || {});
    state.latest = latest;
    state.forecast = parseCSV(forecastText).map((row) => {
      const mae = toNumber(row.mae);
      const mape = toNumber(row.mape);
      return { country: row.country, mae, mape, level: tierForMape(mape) };
    });
    state.dynamic = dynamic;
    const dynamicRefresh = $('#dynamic-refresh');
    if (dynamicRefresh) dynamicRefresh.addEventListener('click', drawDynamicSamples);
    renderHero();
    setupDataPreview();
    setupForecastPage();
    // 若初始地址就是地图或动态预测，setupTabs 已经触发加载，但数据可能尚未就绪
    const initial = location.hash.replace('#', '');
    if (initial === 'map') ensureMapLoaded();
    if (initial === 'dynamic') ensureDynamicInitialized();
  } catch (error) {
    console.error(error);
    const message = `页面数据加载失败：${error.message}。请刷新重试，或直接下载完整数据与图片。`;
    const stats = $('#hero-stats');
    if (stats) stats.innerHTML = `<div class="stat"><div class="value">加载失败</div><div class="label">${escapeHTML(error.message)}</div></div>`;
    const table = $('#data-table');
    if (table) table.innerHTML = `<div class="empty-state">${escapeHTML(message)}</div>`;
  }
}

document.addEventListener('DOMContentLoaded', init);
