import altair as alt
import pandas as pd
import streamlit as st

from .deployment import dbscan_sites, select_deployment
from .network_map import map_paths, map_sites, offline_map


DEPLOYMENT_LABELS = {"A": "A：成本优先", "B": "B：覆盖优先", "C": "C：综合折中"}


def deployment_label(identifier):
    return DEPLOYMENT_LABELS.get(identifier, f"Pareto 方案 {identifier}")


def chart(rows):
    return alt.Chart(alt.Data(values=rows))


def show(figure):
    st.altair_chart(figure, width="stretch")


def fit_charts(data, scores, xlabel, ticks, window=None):
    if data["bars"]:
        axis = {"title": xlabel, "scale": alt.Scale(domain=[0, ticks[-1]], nice=False),
                "axis": alt.Axis(values=ticks)}
        bars = chart(data["bars"]).mark_bar(color="#b5d3db", opacity=.7, clip=True).encode(
            x=alt.X("start:Q", **axis), x2="end:Q", y=alt.Y("density:Q", title="密度"))
        layers = [bars]
        if window:
            layers.insert(0, chart([{"low": window[0], "high": window[1]}])
                          .mark_rect(color="#d9eddc", opacity=.7, clip=True)
                          .encode(x=alt.X("low:Q", **axis), x2="high:Q"))
        if data["curves"]:
            layers.append(chart(data["curves"]).mark_line(strokeWidth=2, clip=True).encode(
                alt.X("x:Q", **axis), alt.Y("density:Q", title="密度"),
                alt.Color("series:N", title="分布"), tooltip=["series:N", "x:Q", "density:Q"]))
        show(alt.layer(*layers).properties(height=270))
    if scores:
        best = min(scores, key=scores.get)
        rows = [{"分量数": count, "BIC": score, "选中": count == best} for count, score in scores.items()]
        base = chart(rows).encode(alt.X("分量数:O"), alt.Y("BIC:Q", scale=alt.Scale(zero=False)))
        show((base.mark_line(color="#688495") + base.mark_point(filled=True, size=105).encode(
            color=alt.condition("datum.选中", alt.value("#0e766e"), alt.value("#8299ad")),
            tooltip=["分量数:O", "BIC:Q"])).properties(height=180))
    if data["components"]:
        st.dataframe(data["components"], hide_index=True)


def grid_view(grid):
    if not grid.get("cells"):
        st.info(grid.get("reason", "本轮没有可用于网格分类的样本。"))
        return
    step = grid["step"]/2
    rows = [{**row, "西": row["经度"]-step, "东": row["经度"]+step, "南": row["纬度"]-step, "北": row["纬度"]+step}
            for row in grid["cells"]]
    st.caption(f"网格步长 {grid['step']:.3f}°，流量分界 {grid['flow']:.2f}，取送比分界 {grid['ratio']:.3f}")
    left, right = st.columns(2)
    with left:
        show(chart(rows).mark_rect(opacity=.75).encode(
            alt.X("西:Q", title="经度", scale=alt.Scale(zero=False)), x2="东:Q",
            y=alt.Y("南:Q", title="纬度", scale=alt.Scale(zero=False)), y2="北:Q",
            color="类别:N", tooltip=["类别:N", "簇:N", "取货量:Q", "送达量:Q"]).properties(height=365))
    with right:
        points = chart(rows).mark_circle(size=43, opacity=.55).encode(
            alt.X("总流量:Q"), alt.Y("取送比:Q"), color="类别:N", tooltip=["簇:N", "总流量:Q", "取送比:Q"])
        cross = chart(grid["centres"]).mark_point(shape="cross", size=160, color="#182c41", strokeWidth=2).encode(
            x="总流量:Q", y="取送比:Q", tooltip=["簇:N", "总流量:Q", "取送比:Q"])
        vertical = chart([{"界线": grid["flow"]}]).mark_rule(strokeDash=[4, 3]).encode(x="界线:Q")
        horizontal = chart([{"界线": grid["ratio"]}]).mark_rule(strokeDash=[4, 3]).encode(y="界线:Q")
        show((points + cross + vertical + horizontal).properties(height=365))


def clusters_view(data):
    st.caption(f"邻域半径 {data['eps']:.1f} m，最小样本数 {data['minimum']:,}。灰色为噪声，十字为簇中心")
    for role, col in zip(("取货", "送达"), st.columns(2)):
        group = data[role]
        distinct = len(group["centres"])
        with col:
            st.caption(f"{role}：{distinct} 个簇，噪声记录 {group['noise']:,}/{group['total']:,}")
            base = {
                "x": alt.X("经度:Q", scale=alt.Scale(zero=False)),
                "y": alt.Y("纬度:Q", scale=alt.Scale(zero=False)),
                "tooltip": ["簇:N", "订单:Q", alt.Tooltip("经度:Q", format=".6f"), alt.Tooltip("纬度:Q", format=".6f")],
            }
            points = chart(group["points"]).mark_circle(size=40, opacity=.65).encode(
                **base, color=alt.condition("datum.簇 === '噪声'", alt.value("#a9b3be"), alt.Color("簇:N")))
            if distinct:
                points = points + chart(group["centres"]).mark_point(shape="cross", size=115, color="#101d32",
                                                                     strokeWidth=2).encode(**base)
            show(points.properties(height=330))


def deployment_view(network, report, on_apply):
    options = report.get("options")
    if not options:
        st.info("本轮未生成部署备选。")
        return
    named = report["named"]
    rows = []
    for identifier, option in options.items():
        cost, loss, reliance = option["objectives"]
        names = " / ".join(deployment_label(key) for key, value in named.items() if value == identifier)
        rows.append({"编号": identifier, "代表方案": names, "总成本（元）": cost, "价值加权覆盖率": 1-loss,
                     "地面依赖度": reliance, "Hub": sum(option["hubs"]), "Spoke": sum(option["spokes"]),
                     "走廊": len(option["corridors"])})
    show(chart(rows).mark_circle(size=80, opacity=.78).encode(
        alt.X("总成本（元）:Q"), alt.Y("价值加权覆盖率:Q", axis=alt.Axis(format=".0%")),
        color=alt.Color("地面依赖度:Q", legend=alt.Legend(format=".0%")),
        tooltip=["编号:O", "代表方案:N", "总成本（元）:Q", "Hub:Q", "Spoke:Q", "走廊:Q",
                 alt.Tooltip("价值加权覆盖率:Q", format=".1%"), alt.Tooltip("地面依赖度:Q", format=".1%")])
         .properties(height=320))
    st.dataframe([{"方案": deployment_label(key), **next(row for row in rows if row["编号"] == identifier)}
                  for key, identifier in named.items()], hide_index=True)
    identifiers = [*DEPLOYMENT_LABELS, *options]
    active = network.diagnostics.get("active_deployment", "C")
    selected = st.selectbox("预览部署方案", identifiers, index=identifiers.index(active),
                            key=f"deployment_preview_{st.session_state.map_revision}", format_func=deployment_label)
    option = options[named.get(selected, selected)]
    preview = select_deployment(network, option)
    st.caption(f"预览：{sum(option['hubs'])} 个 Hub、{sum(option['spokes'])} 个 Spoke，共 {len(preview.routes)} 条可调度路径。")
    show(offline_map(preview, map_sites(preview, False), list(map_paths(preview, preview.diagnostics["hub_corridors"])),
                     (("取货点", preview.origin), ("目的地", preview.origin))))
    if st.button("设为当前航网", disabled=preview == network):
        on_apply(select_deployment(network, option, selection=selected))


def algorithm_results(network, model, planning, report, on_apply):
    st.divider()
    st.header("算法结果与部署方案")
    info = network.diagnostics
    sites = map_sites(network, False)
    hubs = sum(role == "Hub" for _, role, _ in sites.values())
    spokes = sum(role == "Spoke" for _, role, _ in sites.values())
    active = info.get("active_deployment")
    if active is not None:
        st.write(f"当前部署方案：{deployment_label(active)}，两端接驳半径 {network.rules.access_km:g} km。")
    st.write(f"最终启用 {hubs} 个 Hub、{spokes} 个 Spoke，共 {len(network.routes)} 条可调度路径。")
    if "site_candidates" in info:
        candidates, spoke_candidates = info["site_candidates"]
        shortlist = sum(site["role"] == "Hub" for site in network.candidates)
        st.caption(f"候选站：{candidates} 个 Hub、{spoke_candidates} 个 Spoke，贪心入选 {shortlist} 个 Hub。")
    low, high = info["distance_window"]
    method = info.get("candidate_method", "未形成候选站")
    fallback = "，使用备用距离区间" if info["distance_fallback"] else ""
    st.caption(f"适飞距离：{low:.2f}–{high:.2f} km，候选来源：{method}{fallback}。")

    st.subheader("适飞距离 GMM")
    fit = report["distance"]
    targets = "、".join(map(str, fit.get("targets", ()))) or "无"
    st.caption(f"样本 {fit['sample_size']:,} 条，选定 {fit.get('fitted', '—')} 个分量，"
               f"目标分量：{targets}，候选比例：{info['candidate_fraction']:.1%}。")
    fit_charts(fit, fit["bic"], "取送直线距离（km）", [0, 2, 4, 6], info["distance_window"])

    st.subheader("网格 K-means")
    grid_view(report.get("grid", {}))

    st.subheader("DBSCAN 聚类")
    if "cluster_input" in report:
        if "dbscan" not in report:
            details = {}
            with st.spinner("计算取货和送达聚类…"):
                dbscan_sites(network, *report["cluster_input"], planning, details)
            report["dbscan"] = details
        clusters_view(report["dbscan"])
    else:
        st.info("本轮没有通过距离筛选的订单。")

    st.subheader("贪心选址")
    if report.get("greedy"):
        frame = pd.DataFrame(report["greedy"])
        values = frame.melt(id_vars="轮次", value_vars=["累计取货覆盖率", "累计取货价值覆盖率"],
                            var_name="指标", value_name="覆盖率")
        show(alt.Chart(values).mark_line(point=True).encode(
            x=alt.X("轮次:O"), y=alt.Y("覆盖率:Q", axis=alt.Axis(format=".0%")), color="指标:N")
             .properties(height=260))
        st.dataframe(frame, hide_index=True)
        q50, q75 = info["price_cutoffs"]
        if q50 is not None:
            st.caption(f"非拼好饭订单价格分档：P50 为 {q50:.2f} 元，P75 为 {q75:.2f} 元。")
    else:
        st.info("本轮没有入选的 Hub。")

    st.subheader("部署 NSGA-II")
    deployment_view(network, report, on_apply)

    st.subheader("分时地面估时")
    hours = [{"小时": h, "估时": metric, "分钟/km": value}
             for h, values in enumerate(model.quantiles) for metric, value in zip(("P50", "P90"), values)]
    show(chart(hours).mark_line(point=True).encode(x="小时:O", y="分钟/km:Q", color="估时:N",
                                                    tooltip=["小时:O", "估时:N", "分钟/km:Q"])
         .properties(height=240))
    hour = st.selectbox("查看取货时段", range(24), index=12, format_func=lambda h: f"{h:02d}:00")
    detail = model.diagnostics[hour]
    used = "、".join(f"{h:02d}:00" for h in detail["hours"])
    st.caption(f"{detail['samples']:,} 条样本，{detail['components']} 个分量。样本时段：{used}。")
    fit_charts(report["speed"][tuple(detail["hours"])], detail["bic"], "有效速度（km/h）", list(range(0, 31, 5)))
