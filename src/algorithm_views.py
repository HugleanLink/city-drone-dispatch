import altair as alt
import pandas as pd
import streamlit as st

from .deployment import dbscan_sites, select_deployment
from .network_map import map_paths, map_sites, offline_map


def chart(rows):
    return alt.Chart(alt.Data(values=rows))


def show(figure):
    st.altair_chart(figure, width="stretch")


def fit_charts(data, scores, xlabel, window=None):
    if data["bars"]:
        bars = chart(data["bars"]).mark_bar(color="#b5d3db", opacity=.7).encode(
            x=alt.X("start:Q", title=xlabel), x2="end:Q", y=alt.Y("density:Q", title="密度"))
        layers = [bars]
        if window:
            layers.insert(0, chart([{"low": window[0], "high": window[1]}])
                          .mark_rect(color="#d9eddc", opacity=.7).encode(x="low:Q", x2="high:Q"))
        if data["curves"]:
            layers.append(chart(data["curves"]).mark_line(strokeWidth=2).encode(
                alt.X("x:Q", title=xlabel), alt.Y("density:Q", title="密度"),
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
    st.caption(f"网格步长 {grid['step']:.3f}° · 流量分界 {grid['flow']:.2f} · 取送比分界 {grid['ratio']:.3f}")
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
    st.caption(f"邻域半径 {data['eps']:.1f} m · 最小样本数 {data['minimum']:,} · 灰色为噪声，十字为簇中心")
    for role, col in zip(("取货", "送达"), st.columns(2)):
        group = data[role]
        distinct = len(group["centres"])
        with col:
            st.caption(f"{role} · {distinct} 个簇 · 噪声记录 {group['noise']:,}/{group['total']:,}")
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
    labels = {"A": "A · 成本优先", "B": "B · 覆盖优先", "C": "C · 综合折中"}
    rows = []
    for identifier, option in options.items():
        cost, loss, reliance = option["objectives"]
        names = " / ".join(labels[key] for key, value in named.items() if value == identifier)
        rows.append({"编号": identifier, "代表方案": names, "总成本（元）": cost, "价值加权覆盖率": 1-loss,
                     "地面依赖度": reliance, "Hub": sum(option["hubs"]), "Spoke": sum(option["spokes"]),
                     "走廊": len(option["corridors"])})
    show(chart(rows).mark_circle(size=80, opacity=.78).encode(
        alt.X("总成本（元）:Q"), alt.Y("价值加权覆盖率:Q", axis=alt.Axis(format=".0%")),
        color=alt.Color("地面依赖度:Q", legend=alt.Legend(format=".0%")),
        tooltip=["编号:O", "代表方案:N", "总成本（元）:Q", "Hub:Q", "Spoke:Q", "走廊:Q",
                 alt.Tooltip("价值加权覆盖率:Q", format=".1%"), alt.Tooltip("地面依赖度:Q", format=".1%")])
         .properties(height=320))
    st.dataframe([{"方案": labels[key], **next(row for row in rows if row["编号"] == identifier)}
                  for key, identifier in named.items()], hide_index=True)
    identifiers = [*labels, *options]
    selected = st.selectbox("预览部署方案", identifiers, index=2,
                            format_func=lambda x: labels[x] if x in labels else f"Pareto 方案 {x}")
    option = options[named.get(selected, selected)]
    preview = select_deployment(network, option)
    st.caption(f"预览 · {sum(option['hubs'])} 个 Hub · {sum(option['spokes'])} 个 Spoke · {len(preview.routes)} 条可调度路径")
    show(offline_map(preview, map_sites(preview, False), list(map_paths(preview, preview.diagnostics["hub_corridors"])),
                     (("取货点", preview.origin), ("目的地", preview.origin))))
    if st.button("设为当前航网", disabled=preview == network):
        on_apply(preview)


def joint_view(report, key):
    with st.expander("联合调度算法结果"):
        names, options = report["named"], report["options"]
        selected = st.selectbox("查看联合方案", [*names, *options], key=key,
                                format_func=lambda x: x if x in names else f"Pareto 方案 {x}")
        rows = [{"编号": identifier, "价值加权耗时": option["objectives"][0],
                 "骑手占用 分钟": option["objectives"][1], "成本 元": option["objectives"][2]}
                for identifier, option in options.items()]
        show(chart(rows).mark_circle(size=90, opacity=.8).encode(
            x="价值加权耗时:Q", y="骑手占用 分钟:Q", color="成本 元:Q",
            tooltip=["编号:O", "价值加权耗时:Q", "骑手占用 分钟:Q", alt.Tooltip("成本 元:Q", format=".2f")])
             .properties(height=200))
        st.dataframe([{"方案": label, **next(row for row in rows if row["编号"] == identifier)}
                      for label, identifier in names.items()], hide_index=True)
        return options[names.get(selected, selected)]


def algorithm_results(network, model, planning, report, on_apply):
    with st.expander("算法结果与部署方案"):
        mode = st.radio("查看算法", ("适飞距离 GMM", "网格 K-means", "DBSCAN 聚类", "贪心选址",
                                   "部署 NSGA-II", "分时地面估时"), horizontal=True)
        info = network.diagnostics
        if mode == "适飞距离 GMM":
            fit = report["distance"]
            st.caption(f"拟合样本 {fit['sample_size']:,} 条 · 选定 {fit.get('fitted', '—')} 个分量 · "
                       f"目标分量 {', '.join(map(str, fit.get('targets', ()))) or '—'} · "
                       f"候选比例 {info['candidate_fraction']:.1%}")
            fit_charts(fit, fit["bic"], "取送直线距离（km）", info["distance_window"])
        elif mode == "网格 K-means":
            grid_view(report.get("grid", {}))
        elif mode == "DBSCAN 聚类":
            if st.checkbox("查看 DBSCAN 聚类图"):
                if "cluster_input" not in report:
                    st.info("本轮没有通过距离筛选的订单。")
                    return
                if "dbscan" not in report:
                    details = {}
                    with st.spinner("计算取货和送达聚类…"):
                        dbscan_sites(network, *report["cluster_input"], planning, details)
                    report["dbscan"] = details
                st.caption("本轮实际候选来源为 " + info.get("candidate_method", "无"))
                clusters_view(report["dbscan"])
        elif mode == "贪心选址":
            if not report.get("greedy"):
                st.info("本轮没有入选的 Hub。")
                return
            frame = pd.DataFrame(report["greedy"])
            show(alt.Chart(frame.melt(id_vars="轮次", value_vars=["累计取货覆盖率", "累计取货价值覆盖率"],
                                      var_name="指标", value_name="覆盖率")).mark_line(point=True).encode(
                x=alt.X("轮次:O"), y=alt.Y("覆盖率:Q", axis=alt.Axis(format=".0%")), color="指标:N")
                 .properties(height=260))
            st.dataframe(frame, hide_index=True)
            site = st.selectbox("查看入选 Hub", frame["站点"].tolist())
            row = next(item for item in report["greedy"] if item["站点"] == site)
            st.caption(f"{site} · 新增取货覆盖 {row['新增取货覆盖']:,} 单 · "
                       f"新增价值 {row['新增价值']:.1f} · 高耗时加成乘数 {row['加成']:.3f}")
            q50, q75 = info["price_cutoffs"]
            if q50 is not None:
                st.caption(f"非拼好饭订单价格分档 · P50 {q50:.2f} 元 · P75 {q75:.2f} 元")
        elif mode == "部署 NSGA-II":
            deployment_view(network, report, on_apply)
        else:
            hours = [{"小时": h, "估时": metric, "分钟/km": value}
                     for h, values in enumerate(model.quantiles) for metric, value in zip(("P50", "P90"), values)]
            show(chart(hours).mark_line(point=True).encode(x="小时:O", y="分钟/km:Q", color="估时:N",
                                                            tooltip=["小时:O", "估时:N", "分钟/km:Q"])
                 .properties(height=240))
            hour = st.selectbox("查看取货时段", range(24), index=12, format_func=lambda h: f"{h:02d}:00")
            detail = model.diagnostics[hour]
            st.caption(f"{detail['samples']:,} 条样本 · {detail['components']} 个分量 · "
                       + "、".join(f"{h:02d}:00" for h in detail["hours"]))
            fit_charts(report["speed"][tuple(detail["hours"])], detail["bic"], "有效速度（km/h）")
