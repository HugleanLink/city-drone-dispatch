"use strict";

const statusLine = document.getElementById("status");
const post = (type, data = {}) => window.parent.postMessage(
  { isStreamlitMessage: true, type, ...data }, "*"
);
let map;
let overlays;
let viewKey;
let sequence = 0;

function showStatus(message) {
  statusLine.textContent = message;
  statusLine.hidden = !message;
}

function label(text) {
  const element = document.createElement("span");
  element.textContent = text;
  return element;
}

function initialize() {
  map = L.map("map", { scrollWheelZoom: false });
  L.control.scale({ imperial: false }).addTo(map);
  const tiles = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
  });
  let ok = 0;
  let errors = 0;
  tiles.on("loading", () => {
    ok = 0;
    errors = 0;
    showStatus("正在加载 OpenStreetMap 底图…");
  });
  tiles.on("tileload", () => { ok += 1; });
  tiles.on("tileerror", () => { errors += 1; });
  tiles.on("load", () => {
    showStatus(!errors ? "" : ok ? "部分底图未加载，仍可点选。" : "街道底图未加载，仍可查看航网和点选。");
  });
  tiles.addTo(map);
  overlays = L.layerGroup().addTo(map);
  map.on("click", ({ latlng }) => {
    post("streamlit:setComponentValue", {
      value: { lat: latlng.lat, lng: latlng.lng, selection: `${performance.timeOrigin}:${++sequence}` },
      dataType: "json"
    });
  });
  new ResizeObserver(() => map.invalidateSize()).observe(document.getElementById("map"));
}

window.addEventListener("message", event => {
  if (event.source !== window.parent || event.data?.type !== "streamlit:render") return;
  if (!window.L) {
    showStatus("地图组件未初始化，可切换到航网示意图。");
    return;
  }
  const { bounds, paths, sites, endpoints } = event.data.args;
  if (!map) initialize();
  const nextKey = JSON.stringify(bounds);
  if (nextKey !== viewKey) {
    map.fitBounds(bounds);
    viewKey = nextKey;
  }
  overlays.clearLayers();
  for (const path of paths) {
    L.polyline(path.points, {
      color: path.corridor ? "#725296" : "#c7212a",
      dashArray: path.corridor ? "5 6" : undefined,
      opacity: .8,
      weight: 2
    }).bindTooltip(label(path.label)).addTo(overlays);
  }
  for (const site of sites) {
    L.circleMarker(site.point, {
      radius: site.radius,
      color: "#fff",
      weight: 1.5,
      fillColor: site.color,
      fillOpacity: .95
    }).bindTooltip(label(site.label)).addTo(overlays);
  }
  for (const endpoint of endpoints) {
    L.circleMarker(endpoint.point, {
      radius: 8,
      color: "#26384a",
      weight: 2,
      fillColor: endpoint.color,
      fillOpacity: .9
    }).bindTooltip(label(endpoint.label)).addTo(overlays);
  }
});
post("streamlit:componentReady", { apiVersion: 1 });
post("streamlit:setFrameHeight", { height: 502 });
