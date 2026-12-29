import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ===================== 配置路径 =====================
result_csv = r"D:\covid_analysis\output\forecast_mae_result.csv"
raw_data_path = r"D:\covid_analysis\data\processed\covid_cleaned.csv"
out_dir = r"D:\covid_analysis\output"
fig_dir = os.path.join(out_dir, "figures")
os.makedirs(fig_dir, exist_ok=True)

# ---------------------- 方案A：MAE + MAPE 汇总统计 ----------------------
print("===== 【方案A 汇总统计】 =====")
df_res = pd.read_csv(result_csv)

df_mae_valid = df_res.dropna(subset=["mae"])
df_mape_valid = df_res.dropna(subset=["mape"])

print(f"MAE 有效国家数量：{len(df_mae_valid)}")
print(f"MAE 均值：{df_mae_valid['mae'].mean():.2f}")
print(f"MAE 中位数：{df_mae_valid['mae'].median():.2f}")
print(f"MAE 标准差：{df_mae_valid['mae'].std():.2f}")

print(f"\nMAPE 有效国家数量：{len(df_mape_valid)}")
print(f"MAPE 均值：{df_mape_valid['mape'].mean():.2f} %")
print(f"MAPE 中位数：{df_mape_valid['mape'].median():.2f} %")
print(f"MAPE 标准差：{df_mape_valid['mape'].std():.2f} %")

bins = [0, 10, 30, 100, np.inf]
labels = ["<10%（优秀）", "10%~30%（良好）", "30%~100%（较差）", "≥100%（很差）"]
df_mape_valid = df_mape_valid.copy()
df_mape_valid["mape_level"] = pd.cut(
    df_mape_valid["mape"], bins=bins, labels=labels, right=False
)

print("\n==== MAPE 区间分布统计 ====")
dist_count = df_mape_valid["mape_level"].value_counts().sort_index()
print(dist_count)

summary_df = pd.DataFrame({
    "指标": [
        "MAE有效国家数", "MAE均值", "MAE中位数", "MAE标准差",
        "MAPE有效国家数", "MAPE均值(%)", "MAPE中位数(%)", "MAPE标准差(%)"
    ],
    "数值": [
        len(df_mae_valid),
        round(df_mae_valid["mae"].mean(), 2),
        round(df_mae_valid["mae"].median(), 2),
        round(df_mae_valid["mae"].std(), 2),
        len(df_mape_valid),
        round(df_mape_valid["mape"].mean(), 2),
        round(df_mape_valid["mape"].median(), 2),
        round(df_mape_valid["mape"].std(), 2)
    ]
})
summary_df.to_csv(os.path.join(out_dir, "summary_stat.csv"), index=False)
dist_count.to_csv(os.path.join(out_dir, "mape_distribution.csv"))
print("\n汇总统计文件已保存到 output 文件夹\n")

# ---------------------- 方案B：分层抽样 + 四图拼接 ----------------------
print("===== 【方案B 分层抽样选取样本绘图】 =====")
df_all = pd.read_csv(raw_data_path, parse_dates=["date"])

def forecast_one_country(df_country, country_name, test_size=14):
    series = df_country["new_cases"].copy()
    series = series.fillna(0)
    series[series < 0] = 0

    if len(series) <= test_size:
        return None, None

    train = series.iloc[:-test_size]
    test = series.iloc[-test_size:]

    try:
        model = ExponentialSmoothing(
            train,
            trend="add",
            seasonal="add",
            seasonal_periods=7
        )
        fit_result = model.fit()
        pred = fit_result.forecast(steps=test_size)
        return test, pred
    except Exception as e:
        print(f"{country_name} 绘图预测失败：{e}")
        return None, None

# 按误差等级各选一个国家
sample_list = []
for level in labels:
    group = df_mape_valid[df_mape_valid["mape_level"] == level]
    if len(group) > 0:
        pick = group.sample(1, random_state=42).iloc[0]
        sample_list.append({
            "country": pick["country"],
            "level": level,
            "mape": pick["mape"]
        })

print("本次选中样本：")
for s in sample_list:
    print(f"{s['country']} | {s['level']} | MAPE={s['mape']:.2f}%")

# 创建 2×2 子图
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
axes = axes.flatten()

for idx, item in enumerate(sample_list):
    ax = axes[idx]
    country = item["country"]

    df_c = df_all[df_all["country"] == country].copy()
    df_c = df_c.set_index("date").sort_index()

    test_series, pred_series = forecast_one_country(df_c, country)

    if test_series is None or pred_series is None:
        ax.text(0.5, 0.5, f"{country}\n预测失败", ha="center", va="center")
        ax.set_title(f"{country} | {item['level']}")
        continue

    ax.plot(
        test_series.index,
        test_series.values,
        label="真实新增病例",
        marker="o",
        markersize=3
    )
    ax.plot(
        test_series.index,
        pred_series.values,
        label="预测值",
        marker="x",
        markersize=3
    )

    ax.set_title(
        f"{country}｜{item['level']}｜MAPE={item['mape']:.2f}%",
        fontsize=11
    )
    ax.set_xlabel("日期")
    ax.set_ylabel("新增病例")
    ax.legend(fontsize=9)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(alpha=0.3)

# 如果不足 4 个样本，隐藏多余子图
for j in range(len(sample_list), 4):
    axes[j].axis("off")

fig.suptitle(
    "不同预测误差等级下的新增病例预测结果对比",
    fontsize=15,
    fontweight="bold"
)
plt.tight_layout(rect=[0, 0, 1, 0.96])

combined_path = os.path.join(fig_dir, "forecast_4_samples_combined.png")
plt.savefig(combined_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"\n四图拼接完成：{combined_path}")
