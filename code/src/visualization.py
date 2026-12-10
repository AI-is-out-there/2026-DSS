"""Report figures and a standalone Folium map from the spatial cache."""
from branca.colormap import LinearColormap
from branca.element import MacroElement, Template
import folium
from folium.plugins import FastMarkerCluster, HeatMap
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import shapely

from .fuzzy import (INPUT_NODES, INPUT_TERMS, OUTPUT_MEMBERSHIP, OUTPUT_TERMS,
                    UNIVERSE, aggregated_membership, mamdani, membership)

LABELS = {
    "baseline": "Исходное состояние", "weighted": "Взвешенная сумма",
    "mamdani": "Мамдани", "greedy": "Жадный охват", "combined": "Мамдани + жадный охват",
}
COLORS = {
    "baseline": "#4b5563", "weighted": "#b45309", "mamdani": "#7e22ce",
    "greedy": "#0369a1", "combined": "#be123c",
}
OSM = "© OpenStreetMap contributors · ODbL 1.0"


def plot_figures(gpkg, comparison, sensitivity, scores, radius, thresholds, trace, directory):
    directory.mkdir(parents=True, exist_ok=True)
    boundary = gpd.read_file(gpkg, layer="boundary")
    grid = gpd.read_file(gpkg, layer="grid")
    parking = gpd.read_file(gpkg, layer="existing_parking")
    geo_label = "Центр Москвы" if boundary.scope.iloc[0] == "smoke" else "Москва"
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, number, name, geo=False):
        if geo:
            fig.text(.01, .01, OSM, color="#475569", fontsize=9)
        fig.savefig(directory / f"{number:02d}_{name}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    for number, name, title, column, cmap, legend in (
        (1, "existing", "Существующие велопарковки", None, None, None),
        (2, "demand", "Потенциальный спрос", "w", "YlOrRd", "Вес спроса в ячейке (логарифм ln(1+w))"),
        (3, "gap", f"Дефицит велопарковок при R = {radius} м", f"ParkingGap_{radius}",
         "magma", "Доля непокрытого локального спроса"),
    ):
        fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
        boundary.plot(ax=ax, color="#f1f5f9", edgecolor="#64748b", linewidth=.7)
        if column is None:
            parking.plot(ax=ax, color="#0369a1", markersize=4, alpha=.62)
        else:
            values = np.log1p(grid[column]) if column == "w" else grid[column]
            grid.plot(ax=ax, column=values, cmap=cmap, vmin=0,
                      vmax=1 if column != "w" else None, legend=True,
                      legend_kwds={"label": legend, "shrink": .63})
            boundary.boundary.plot(ax=ax, color="#64748b", linewidth=.5)
        ax.set_title(f"{geo_label} · {title}", pad=12)
        ax.set_axis_off()
        save(fig, number, name, geo=True)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for nodes, label in zip(INPUT_NODES, INPUT_TERMS):
        axes[0, 0].plot(UNIVERSE, membership(UNIVERSE, nodes), label=label)
    for curve, label in zip(OUTPUT_MEMBERSHIP, OUTPUT_TERMS):
        axes[0, 1].plot(UNIVERSE, curve, label=label)
    for ax, title in zip(axes[0], ("Входные функции принадлежности", "Функции принадлежности выхода")):
        ax.set(title=title, ylabel="Степень принадлежности", xlabel="Значение")
        ax.legend(fontsize=8, loc="upper center", ncols=2)
    example = np.array([[.70, .50, .50, .70]])
    aggregate = aggregated_membership(example)[0]
    ax = axes[1, 0]
    ax.fill_between(UNIVERSE, aggregate, color="#7e22ce", alpha=.35)
    ax.axvline(mamdani(example)[0], color="#7e22ce", linestyle="--", label="Центр тяжести")
    ax.set(title="Пример агрегации и дефаззификации", xlabel="Привлекательность",
           ylabel="Степень принадлежности", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    axes[1, 1].hist(scores, bins=np.linspace(0, 1, 31), color="#7e22ce")
    axes[1, 1].set(title="Оценки кандидатов", xlabel="Привлекательность", ylabel="Количество")
    save(fig, 4, "membership")

    fig = plt.figure(figsize=(8, 6), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    x, y = np.meshgrid(np.linspace(0, 1, 51), np.linspace(0, 1, 51))
    fixed = np.full(x.size, .5)
    z = mamdani(np.column_stack([x.ravel(), fixed, fixed, y.ravel()])).reshape(x.shape)
    surface = ax.plot_surface(x, y, z, cmap="viridis", vmin=0, vmax=1)
    ax.set(title="Поверхность Мамдани · транспорт и велодоступность = 0,5",
           xlabel="Потенциальный спрос", ylabel="Дефицит парковок", zlim=(0, 1))
    fig.colorbar(surface, ax=ax, shrink=.65, label="Привлекательность")
    save(fig, 5, "surface")

    def bars(number, name, frame, column, title, label, percent=False):
        fig, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")
        bars = ax.barh([LABELS[m] for m in frame.method], frame[column],
                       color=[COLORS[m] for m in frame.method])
        ax.invert_yaxis()
        fmt = "%.3f" if column == "runtime_s" else "%.1f"
        values = [f"{value:.2%}" if percent else fmt % value for value in frame[column]]
        ax.bar_label(bars, labels=values, padding=4)
        ax.margins(x=.19)
        if percent:
            ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set(title=title, xlabel=label)
        save(fig, number, name)

    bars(6, "coverage", comparison, "weighted_coverage", "Охват потенциального спроса", "Взвешенный охват", True)
    bars(7, "distance", comparison, "mean_distance_m", "Расстояние до ближайшей велопарковки", "Среднее расстояние, м")
    bars(11, "runtime", comparison[comparison.method != "baseline"], "runtime_s",
         "Время расчёта оценок и выбора площадок", "Время, с")

    def lines(ax, scenario, column, label, percent=False):
        frame = sensitivity[sensitivity.parameter == scenario].copy()
        frame["x"] = frame.value.astype(float)
        for method, group in frame.groupby("method", sort=False):
            group = group.sort_values("x")
            ax.plot(group.x, group[column], "-o", color=COLORS[method], label=LABELS[method])
        if column == "weighted_coverage" and scenario in ("K", "R"):
            base = frame.drop_duplicates("x").sort_values("x")
            ax.plot(base.x, base.baseline_weighted_coverage, "--", color=COLORS["baseline"],
                    label=LABELS["baseline"])
        ax.set_xticks(sorted(frame.x.unique()))
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.23)
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if frame.method.nunique() > 1:
            ax.legend(fontsize=8)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, column, label in zip(axes, ("weighted_coverage", "point_coverage"),
                                 ("Взвешенный охват", "Доля покрытых точек")):
        lines(ax, "K", column, label, True)
        ax.tick_params(axis="x", labelrotation=35)
        ax.set_xlabel("Бюджет новых парковок K")
    fig.suptitle("Охват потенциального спроса при изменении бюджета")
    save(fig, 8, "sensitivity_k")

    fig, weight_ax = plt.subplots(figsize=(7, 4.6), layout="constrained")
    weights = sensitivity[sensitivity.parameter == "weights"]
    names = {"equal": "Равные", "demand": "Спрос", "transit": "Транспорт", "gap": "Дефицит"}
    weight_ax.bar([names.get(value, value) for value in weights.value], weights.weighted_coverage,
                  color=COLORS["weighted"])
    weight_ax.axhline(comparison.loc[comparison.method == "weighted", "weighted_coverage"].iloc[0],
                      color="#475569", linestyle="--", label="Основные веса")
    weight_ax.yaxis.set_major_formatter(PercentFormatter(1))
    weight_ax.set(title="Охват взвешенной суммы", xlabel="Сценарий весов", ylabel="Взвешенный охват")
    weight_ax.legend(fontsize=8)
    save(fig, 12, "sensitivity_weights")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    lines(axes[0], "R", "weighted_coverage", "Взвешенный охват", True)
    lines(axes[1], "R", "weighted_gain", "Прирост охвата", True)
    for ax in axes:
        ax.set_xlabel("Радиус R, м")
    fig.suptitle("Охват и прирост при изменении радиуса")
    save(fig, 9, "sensitivity_r")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained")
    for ax, column, label, percent in zip(
        axes, ("weighted_coverage", "mean_mamdani", "jaccard_to_main"),
        ("Взвешенный охват", "Средняя оценка Мамдани", "Жаккар к основному опыту"),
        (True, False, False),
    ):
        lines(ax, "alpha", column, label, percent)
        ax.set_xlabel("Коэффициент α")
    fig.suptitle("Чувствительность комбинированного метода")
    save(fig, 10, "sensitivity_alpha")

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.plot(np.arange(len(trace)), trace, color=COLORS["greedy"], label="Жадная траектория")
    ax.axhline(thresholds["geometric_upper_bound"], color="#64748b", linestyle=":",
               label="Граница охвата без разнесения")
    for row in thresholds["targets"]:
        target = row["target"]
        ax.axhline(target, color="#94a3b8", linewidth=.7, linestyle="--")
        if row["first_K"] is not None:
            k = row["first_K"]
            ax.scatter(k, row["coverage_at_first_K"], color=COLORS["greedy"], zorder=3)
            ax.annotate(f"K = {k}", (k, row["coverage_at_first_K"]), xytext=(5, -12),
                        textcoords="offset points")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title="Достижение порогов взвешенного охвата",
           xlabel="Фактически выбранные новые парковки", ylabel="Взвешенный охват")
    ax.legend(loc="lower right")
    save(fig, 13, "coverage_targets")


def aggregate_points(frame, size, weight=None):
    """Aggregate points in projected square bins before converting to WGS84."""
    if frame.empty:
        return []
    bins = frame.assign(ix=np.floor(frame.geometry.x / size), iy=np.floor(frame.geometry.y / size),
                        x=frame.geometry.x, y=frame.geometry.y, mass=1 if weight is None else frame[weight])
    summary = bins.groupby(["ix", "iy"]).agg(x=("x", "mean"), y=("y", "mean"), mass=("mass", "sum"))
    locations = gpd.GeoSeries(gpd.points_from_xy(summary.x, summary.y), crs=frame.crs).to_crs(4326)
    return [[round(p.y, 6), round(p.x, 6), float(w)] for p, w in zip(locations, summary.mass)]


def build_map(gpkg, scenarios, residual_masks, demand_cells, suitability, main_k, radius, destination):
    boundary = gpd.read_file(gpkg, layer="boundary").to_crs(4326)
    criteria = ["Demand", "Transit", "Cycling", f"ParkingGap_{radius}"]
    candidates = gpd.read_file(gpkg, layer="candidates", columns=["candidate_id", *criteria])
    parking = gpd.read_file(gpkg, layer="existing_parking", columns=[]).to_crs(4326)
    cycling = gpd.read_file(gpkg, layer="cycling", columns=[])
    grid = gpd.read_file(gpkg, layer="grid", columns=["cell_id", "x", "y", "w", f"covered_existing_{radius}"])
    center = [55.7558, 37.6176]
    result = folium.Map(location=center, zoom_start=10, tiles=None,
                        control_scale=True, prefer_canvas=True)
    attribution = ('© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>'
                   ' · <a href="https://www.openstreetmap.fr/fonds-de-carte/">HOT / OpenStreetMap France</a>')
    folium.TileLayer("https://{s}.tile.openstreetmap.fr/hot/{z}/{x}/{y}.png", attr=attribution,
                     name="Подложка OpenStreetMap", overlay=True, max_zoom=19).add_to(result)
    west, south, east, north = boundary.total_bounds
    result.fit_bounds([[south, west], [north, east]])
    folium.GeoJson(boundary, name="Граница исследования", style_function=lambda _: {
        "color": "#475569", "weight": 2, "fillColor": "#dbeafe", "fillOpacity": .13,
    }).add_to(result)

    parking_rows = [[round(p.y, 6), round(p.x, 6)] for p in parking.geometry]
    existing = folium.FeatureGroup(name="Существующие велопарковки", show=False).add_to(result)
    FastMarkerCluster(parking_rows, control=False).add_to(existing)
    positive = grid[grid.w > 0].copy()
    positive.geometry = gpd.points_from_xy(positive.x, positive.y, crs=grid.crs)
    demand_points = aggregate_points(positive, 500, "w")
    gap_points = aggregate_points(positive[positive[f"covered_existing_{radius}"] == 0], 500, "w")
    cap = np.quantile([p[2] for p in demand_points], .95)
    heat_layers = (
        ("Потенциальный спрос", demand_points, {.2: "#fde68a", .6: "#f97316", 1.: "#9a3412"}),
        (f"Дефицит парковок · R = {radius} м", gap_points, {.2: "#e9d5ff", .6: "#a855f7", 1.: "#581c87"}),
    )
    for name, points, gradient in heat_layers:
        layer = folium.FeatureGroup(name=name, show=False).add_to(result)
        if points:
            HeatMap([[lat, lon, round(min(mass / cap, 1), 4)] for lat, lon, mass in points],
                    radius=15, blur=17, min_opacity=.22, gradient=gradient).add_to(layer)

    cycling.geometry = cycling.simplify(12, preserve_topology=False)
    lines = [g for g in shapely.get_parts(cycling.to_crs(4326).geometry.array)
             if g.geom_type == "LineString" and not g.is_empty]
    geometry = shapely.MultiLineString(lines)
    folium.GeoJson(geometry, name="Велосипедная инфраструктура", show=False,
                   style_function=lambda _: {"color": "#047857", "weight": 2}).add_to(result)

    layer = folium.FeatureGroup(name="Кандидаты · агрегация 1 км", show=False).add_to(result)
    bins = aggregate_points(candidates, 1000)
    maximum = max(mass for _, _, mass in bins)
    scale = LinearColormap(["#bae6fd", "#075985"], vmin=1, vmax=max(maximum, 2))
    for lat, lon, mass in bins:
        folium.CircleMarker([lat, lon], radius=3 + 4 * (mass / maximum)**.5, stroke=False,
                            fill=True, fill_color=scale(mass), fill_opacity=.72,
                            tooltip=f"Площадок в ячейке 1 км · {int(mass)}").add_to(layer)

    sites_layer = folium.FeatureGroup(name="Новые парковки выбранного сценария").add_to(result)
    residual_layer = folium.FeatureGroup(name="Оставшийся спрос выбранного сценария").add_to(result)
    residual_heat = HeatMap([], radius=15, blur=17, min_opacity=.22,
                            gradient={.2: "#fecdd3", .6: "#e11d48", 1.: "#881337"}).add_to(residual_layer)
    site_ids = sorted({site for row in scenarios for site in row["candidate_ids"]})
    sites = candidates.set_index("candidate_id").loc[site_ids].to_crs(4326)
    points = {}
    for site_id, row in sites.iterrows():
        points[site_id] = [round(row.geometry.y, 6), round(row.geometry.x, 6),
                           *[round(row[name], 3) for name in criteria], round(suitability[site_id], 3)]
    demand_grid = positive.set_index("cell_id").loc[demand_cells]
    data = {}
    for row in scenarios:
        method, k = row["method"], row["K"]
        remaining = aggregate_points(demand_grid.loc[residual_masks[method, k]], 500, "w")
        data.setdefault(method, {})[k] = {
            "sites": row["candidate_ids"],
            "uncovered": [[lat, lon, round(min(mass / cap, 1), 4)] for lat, lon, mass in remaining],
            "actual": row["actual_K"], "coverage": row["weighted_coverage"],
        }
    control = MacroElement()
    control.map_name = result.get_name()
    control.sites_layer = sites_layer.get_name()
    control.heat = residual_heat.get_name()
    control.labels = {m: LABELS[m] for m in data}
    control.colors = COLORS
    control.budgets = sorted({row["K"] for row in scenarios})
    control.main_k = main_k
    control.points = points
    control.scenarios = data
    control.radius = radius
    control._template = Template("""
        {% macro script(this, kwargs) %}
        (() => {
            const map = {{this.map_name}};
            const placements = {{this.sites_layer}};
            const heat = {{this.heat}};
            const points = {{this.points | tojson}};
            const scenarios = {{this.scenarios | tojson}};
            const labels = {{this.labels | tojson}};
            const colors = {{this.colors | tojson}};
            const panel = L.control({position: "topleft"});
            panel.onAdd = () => {
                const box = L.DomUtil.create("div", "leaflet-bar");
                box.id = "parking-scenarios";
                box.style.cssText = "background:#fff;padding:8px 11px;font:13px sans-serif;line-height:1.75";
                box.innerHTML = '<strong>Сценарий размещения</strong><br>' +
                    '<label>Метод <select id="parking-method"></select></label><br>' +
                    '<label>Бюджет <select id="parking-budget"></select></label><br>' +
                    '<span id="parking-coverage"></span><br>' +
                    '<span style="color:#e11d48">●</span> Оставшийся спрос';
                const method = box.querySelector("#parking-method");
                const budget = box.querySelector("#parking-budget");
                for (const [key, label] of Object.entries(labels)) method.add(new Option(label, key));
                for (const k of {{this.budgets | tojson}}) budget.add(new Option(k, k));
                method.value = "combined";
                budget.value = "{{this.main_k}}";
                const update = () => {
                    const scenario = scenarios[method.value][budget.value];
                    placements.clearLayers();
                    scenario.sites.forEach((site, i) => {
                        const [lat, lon, demand, transit, cycling, gap, suitability] = points[site];
                        const popup = '<strong>' + labels[method.value] + ' · № ' + (i + 1) + '</strong><br>' +
                            'Площадка ' + site + '<br>Широта ' + lat + ', долгота ' + lon +
                            '<br>Потенциальный спрос ' + demand + '<br>Транспортная доступность ' + transit +
                            '<br>Велосипедная доступность ' + cycling + '<br>Дефицит парковок ' + gap +
                            ' · R = {{this.radius}} м<br>Привлекательность по Мамдани ' + suitability;
                        L.circleMarker([lat, lon], {radius: 4, color: colors[method.value], fillOpacity: .8})
                            .bindPopup(popup, {maxWidth: 300}).addTo(placements);
                    });
                    heat.setLatLngs(scenario.uncovered);
                    const percentage = (100 * scenario.coverage).toLocaleString("ru", {
                        minimumFractionDigits: 2, maximumFractionDigits: 2
                    });
                    box.querySelector("#parking-coverage").textContent =
                        'Выбрано ' + scenario.actual + ' · охват ' + percentage + '%';
                };
                method.addEventListener("change", update);
                budget.addEventListener("change", update);
                L.DomEvent.disableClickPropagation(box);
                L.DomEvent.disableScrollPropagation(box);
                update();
                return box;
            };
            panel.addTo(map);
        })();
        {% endmacro %}
    """)
    control.add_to(result)
    result.get_root().html.add_child(folium.Element(
        '<div style="position:fixed;bottom:25px;left:12px;z-index:1000;background:#fff;'
        'padding:5px 8px;border:1px solid #cbd5e1;border-radius:4px;font:12px sans-serif">'
        f'<a href="https://www.openstreetmap.org/copyright">{OSM}</a></div>'
    ))
    folium.LayerControl(collapsed=True).add_to(result)
    result.save(str(destination))
