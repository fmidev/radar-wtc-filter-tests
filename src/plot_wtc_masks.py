"""Plot wind turbine masks of all radars on a map together with the turbines from the obstacle list.

Reads the mask files produced by make_wtc_masks.py (using the same configuration
file) and draws one map per task group, combining all radars. Tasks are grouped
by replacing the first number in the task name with a wildcard, so e.g. PPI1_A,
PPI2_A and PPI3_A form the group PPI*_A and their masks are drawn on the same
map. The outlines of the masked areas are drawn in a different colour for each
radar and the wind turbines from the obstacle list are drawn on top.
"""

import argparse
import fnmatch
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import wradlib as wrl  # noqa: E402
import yaml  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from make_wtc_masks import (  # noqa: E402
    load_turbine_data,
    load_turbine_data_est,
    load_turbine_data_nor,
    load_turbine_data_swe,
)

TURBINE_LOADERS = {
    "FIN": load_turbine_data,
    "SWE": load_turbine_data_swe,
    "EST": load_turbine_data_est,
    "NOR": load_turbine_data_nor,
}

TURBINE_COLOR = "#222222"
RANGE_COLOR = "#aaaaaa"
# Mask outline colours, assigned to radars in alphabetical order. The first eight
# are a colour-vision-deficiency checked categorical palette; the rest are darker
# extra hues needed because there are more than eight radars.
RADAR_COLORS = [
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#6250d6",  # violet
    "#e34948",  # red
    "#104281",  # navy
    "#8c510a",  # brown
    "#7a7a00",  # olive
    "#a01a7d",  # plum
]


def _decode(value):
    if isinstance(value, bytes):
        return value.decode("utf8")
    return value


def obstacle_file_date(path):
    """
    Parse the date from an obstacle data file name, following symbolic links.

    Supports e.g. 'ef_efin_area1_obstdata_21_jan_2027.csv', 'LFV_OBSTACLE_DATASET_AREA1_20260122.csv',
    'ESTONIA_AREA_1_OBSTACLE_22012026.xls' and '20260122_Obstacles_Norway_Area1_CRC_349D2094.xml'.

    Returns:
        tuple: (resolved file name, datetime.date or None)
    """
    name = Path(path).resolve().name
    # 21_jan_2027, 16_APR_2026, _2_nov_2023
    m = re.search(r"(\d{1,2})_([A-Za-z]{3})_(\d{4})", name)
    if m:
        try:
            return name, datetime.strptime(f"{m[1]} {m[2].title()} {m[3]}", "%d %b %Y").date()
        except ValueError:
            pass
    # 8-digit dates: YYYYMMDD or DDMMYYYY
    for digits in re.findall(r"(?<!\d)(\d{8})(?!\d)", name):
        for fmt in ("%Y%m%d", "%d%m%Y"):
            try:
                d = datetime.strptime(digits, fmt).date()
            except ValueError:
                continue
            if 2000 <= d.year <= 2100:
                return name, d
    return name, None


def task_group(task):
    """Return task group name, e.g. 'PPI1_A' -> 'PPI*_A'."""
    return re.sub(r"\d+", "*", task, count=1)


def is_selected(mask_info, args):
    """Check whether a mask dataset matches the --tasks, --datasets and --elangles selections."""
    if args.tasks is not None and not any(fnmatch.fnmatchcase(mask_info["task"], p) for p in args.tasks):
        return False
    if args.datasets is not None and not any(fnmatch.fnmatchcase(mask_info["dataset"], p) for p in args.datasets):
        return False
    if args.elangles is not None and not any(
        abs(mask_info["elangle"] - e) <= args.elangle_tolerance for e in args.elangles
    ):
        return False
    return True


def read_mask_file(path):
    """
    Read all masks from a mask file.

    Returns:
        tuple: (radar_lonlatalt, list of dicts with keys dataset, task, elangle, rstart, rscale, mask)
    """
    masks = []
    with h5py.File(path, "r") as f:
        where = f["where"].attrs
        radar_lonlatalt = np.array([where["lon"], where["lat"], where["height"]], dtype=float)

        for dsname in f.keys():
            if not dsname.startswith("dataset"):
                continue
            ds = f[dsname]
            task = _decode(ds["how"].attrs.get("task", dsname)) if "how" in ds else dsname
            masks.append(
                {
                    "dataset": dsname,
                    "task": task,
                    "elangle": float(ds["where"].attrs["elangle"]),
                    # ODIM rstart is in km, rscale in m
                    "rstart": float(ds["where"].attrs.get("rstart", 0.0)) * 1000.0,
                    "rscale": float(ds["where"].attrs["rscale"]),
                    "mask": ds["data1/data"][...].astype(bool),
                }
            )
    return radar_lonlatalt, masks


def mask_bin_edges(mask_info, radar_lonlatalt):
    """
    Return x, y coordinates of the mask bin corners.

    Coordinates are in metres in the radar-centred azimuthal equidistant projection,
    calculated with wradlib using the 4/3 effective Earth radius model, so the
    bending of the beam in the atmosphere is taken into account.
    """
    nrays, nbins = mask_info["mask"].shape
    # Ray i covers azimuths [i, i+1) * 360 / nrays degrees, starting from north
    azim_edges = np.linspace(0.0, 360.0, nrays + 1)
    range_edges = mask_info["rstart"] + mask_info["rscale"] * np.arange(nbins + 1)
    xyz, _ = wrl.georef.spherical_to_xyz(range_edges, azim_edges, mask_info["elangle"], radar_lonlatalt)
    xyz = xyz[0]  # single elevation, shape (nrays + 1, nbins + 1, 3)
    return xyz[..., 0], xyz[..., 1]


def mask_outline_grid(mask_info, radar_lonlatalt):
    """
    Return x, y coordinates of the mask bin centres and the mask padded for contouring.

    A copy of the first ray is appended after the last one so that outlines close
    across north, and an empty range bin is appended so that outlines close at the
    maximum range. Coordinates are calculated with wradlib using the 4/3 effective
    Earth radius model.
    """
    nrays, nbins = mask_info["mask"].shape
    azims = (np.arange(nrays + 1) + 0.5) * 360.0 / nrays
    ranges = mask_info["rstart"] + mask_info["rscale"] * (np.arange(nbins + 1) + 0.5)
    xyz, _ = wrl.georef.spherical_to_xyz(ranges, azims, mask_info["elangle"], radar_lonlatalt)
    xyz = xyz[0]
    mask = np.zeros((nrays + 1, nbins + 1))
    mask[:nrays, :nbins] = mask_info["mask"]
    mask[nrays, :nbins] = mask_info["mask"][0]
    return xyz[..., 0], xyz[..., 1], mask


def radar_crs(radar_lonlatalt):
    return ccrs.AzimuthalEquidistant(central_longitude=radar_lonlatalt[0], central_latitude=radar_lonlatalt[1])


def add_map_features(ax):
    try:
        ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="white", zorder=0)
        ax.add_feature(cfeature.OCEAN.with_scale("10m"), facecolor="#eef3f7", zorder=0)
        ax.add_feature(cfeature.LAKES.with_scale("10m"), facecolor="#eef3f7", edgecolor="none", zorder=0)
        ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.4, edgecolor="#555555", zorder=2)
        ax.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=0.5, edgecolor="#555555", zorder=2)
    except Exception as e:  # e.g. no network to download Natural Earth data
        print(f"Could not add map features: {e}")


def map_extent(radars, map_proj, margin=0.03):
    """Bounding box (map coordinates) of all radars' maximum range circles."""
    theta = np.linspace(0, 2 * np.pi, 361)
    xs, ys = [], []
    for radar in radars.values():
        r = radar["max_range"]
        pts = map_proj.transform_points(radar["crs"], r * np.sin(theta), r * np.cos(theta))
        xs.append(pts[:, 0])
        ys.append(pts[:, 1])
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    dx, dy = xs.max() - xs.min(), ys.max() - ys.min()
    return [xs.min() - margin * dx, xs.max() + margin * dx, ys.min() - margin * dy, ys.max() + margin * dy]


def plot_task_group(group, radar_masks, radars, turbine_lonlat, map_proj, outpath, obstacle_info=None):
    """
    Plot masks of one task group for all radars on one map.

    Args:
        group: Task group name, e.g. 'PPI*_A'
        radar_masks: dict radar name -> list of mask dicts belonging to this group
        radars: dict radar name -> dict with keys lonlatalt, crs, max_range, masks
        turbine_lonlat: Array of shape (n_turbines, 2) with [lon, lat]
        map_proj: cartopy projection of the map
        outpath: Output file path
        obstacle_info: Optional text about the obstacle data, shown under the title
    """
    # extent = map_extent(radars, map_proj)
    extent = [-208000.000, 1072000.000, 6390000.000, 7926000.000]
    aspect = (extent[1] - extent[0]) / (extent[3] - extent[2])
    height = 14
    fig = plt.figure(figsize=(height * aspect + 1.5, height))
    ax = fig.add_axes([0.08, 0.06, 0.88, 0.88], projection=map_proj)

    ax.set_extent(extent, crs=map_proj)
    add_map_features(ax)

    theta = np.linspace(0, 2 * np.pi, 361)
    tasks_info = []
    for radar_name, radar in radars.items():
        rcrs = radar["crs"]
        members = radar_masks.get(radar_name, [])
        for m in members:
            if not m["mask"].any():
                continue
            ax.contour(
                m["map_x"],
                m["map_y"],
                m["outline_mask"],
                levels=[0.5],
                colors=[radar["color"]],
                linewidths=0.8,
                transform=map_proj,
                zorder=2,
            )
        if members:
            max_range = max(m["max_range"] for m in members)
            tasks_info.append(f"{radar_name}: " + ", ".join(f"{m['task']} {m['elangle']:.1f}°" for m in members))
        else:
            max_range = radar["max_range"]
            tasks_info.append(f"{radar_name}: no selected tasks")

        ax.plot(
            max_range * np.sin(theta),
            max_range * np.cos(theta),
            color=RANGE_COLOR,
            lw=0.5,
            ls="-" if members else ":",
            transform=rcrs,
            zorder=1,
        )
        ax.plot(0, 0, marker="+", color=radar["color"], ms=9, mew=1.8, transform=rcrs, zorder=4)
        ax.text(
            0,
            0,
            f"  {radar_name}",
            transform=rcrs,
            color=radar["color"],
            fontsize=9,
            fontweight="bold",
            va="bottom",
            ha="left",
            zorder=4,
        )

    ax.scatter(
        turbine_lonlat[:, 0],
        turbine_lonlat[:, 1],
        s=5,
        marker="^",
        color=TURBINE_COLOR,
        linewidths=0,
        transform=ccrs.PlateCarree(),
        zorder=3,
    )

    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#aaaaaa", alpha=0.7)
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": 8}

    title = f"Wind turbine masks {group}"
    if obstacle_info:
        title += f"\n{obstacle_info}"
    ax.set_title(title, fontsize=14)
    handles = [Line2D([], [], color=r["color"], lw=1.5, label=f"{name} mask") for name, r in radars.items()]
    handles += [
        Line2D([], [], marker="^", ls="none", color=TURBINE_COLOR, ms=5, label="Wind turbine"),
        Line2D([], [], color=RANGE_COLOR, lw=0.8, label="Maximum range of task"),
    ]
    legend = ax.legend(handles=handles, loc="upper left", fontsize=9, framealpha=0.9)
    legend.set_zorder(5)
    # Colour radar names to match their outlines
    for text, name in zip(legend.get_texts(), radars):
        text.set_color(radars[name]["color"])
        text.set_fontweight("bold")
    ax.text(
        0.99,
        0.01,
        "\n".join(tasks_info),
        transform=ax.transAxes,
        fontsize=7,
        ha="right",
        va="bottom",
        bbox={"facecolor": "white", "edgecolor": "#aaaaaa", "alpha": 0.9},
        zorder=5,
    )
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    argparser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argparser.add_argument("config", type=str, help="Configuration file path (same as for make_wtc_masks.py)")
    argparser.add_argument("outdir", type=str, help="Output directory for figures")
    argparser.add_argument("--num-skip-rows", type=int, default=1, help="Number of rows to skip in the turbine file")
    argparser.add_argument(
        "--mask-files",
        nargs="+",
        default=None,
        help="Mask files to plot. Default: files given by output_path/output_filename in the config",
    )
    argparser.add_argument("--radars", nargs="+", default=None, help="Only plot these radars (config keys)")
    selection = argparser.add_argument_group(
        "dataset selection", "Select which mask datasets to plot. Given options are combined with AND."
    )
    selection.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        metavar="PATTERN",
        help="Task name patterns (shell-style wildcards), e.g. 'PPI*_A' 'PPI2_*' 'PPI1_M'",
    )
    selection.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        metavar="PATTERN",
        help="Dataset names in the mask files (shell-style wildcards), e.g. dataset1 'dataset1?'",
    )
    selection.add_argument(
        "--elangles", nargs="+", type=float, default=None, metavar="DEG", help="Elevation angles in degrees"
    )
    selection.add_argument(
        "--elangle-tolerance",
        type=float,
        default=0.05,
        metavar="DEG",
        help="Tolerance for matching --elangles (default: %(default)s)",
    )
    args = argparser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    country = config.get("country", "FIN").upper()
    if country not in TURBINE_LOADERS:
        raise ValueError(f"Unsupported country: {country}")
    turbine_lonlatalt = TURBINE_LOADERS[country](config["wind_turbine_list"], skip_rows=args.num_skip_rows)
    print(f"Loaded {len(turbine_lonlatalt)} wind turbines from {config['wind_turbine_list']}")
    obstacle_name, obstacle_date = obstacle_file_date(config["wind_turbine_list"])
    if obstacle_date is not None:
        obstacle_info = f"Obstacle data {obstacle_date:%Y-%m-%d}"
    else:
        print(f"Could not parse date from obstacle file name {obstacle_name}")
        obstacle_info = f"Obstacle data {obstacle_name}"
    print(obstacle_info)

    if args.mask_files is not None:
        mask_files = {Path(p).stem.split("_")[0]: Path(p) for p in args.mask_files}
    else:
        radar_names = args.radars or list(config["example_radar_files"].keys())
        mask_files = {
            radar: Path(config["output_path"]) / config["output_filename"].format(radar_name=radar.lower())
            for radar in radar_names
        }

    # Read masks of all radars and group them by task group
    radars = {}
    groups = defaultdict(lambda: defaultdict(list))
    for radar, path in mask_files.items():
        if not path.exists():
            print(f"Mask file {path} not found, skipping")
            continue
        radar_lonlatalt, masks = read_mask_file(path)
        if not masks:
            print(f"No datasets in mask file {path}, skipping")
            continue
        selected = [m for m in masks if is_selected(m, args)]
        radars[radar] = {
            "lonlatalt": radar_lonlatalt,
            "crs": radar_crs(radar_lonlatalt),
            "masks": masks,
            "selected": selected,
        }
        for m in selected:
            groups[task_group(m["task"])][radar].append(m)
        print(f"{radar}: {len(selected)}/{len(masks)} datasets selected")

    if not radars:
        raise SystemExit("No mask files found")
    if not groups:
        raise SystemExit("No datasets match the selection")

    # Common map projection centred on the radar network
    lonlat = np.array([r["lonlatalt"][:2] for r in radars.values()])
    # ETRS-TM35FIN (EPSG:3067) defined explicitly: ccrs.epsg() limits the domain to
    # the EPSG area of use, so range circles extending outside it give NaN extents
    map_proj = ccrs.TransverseMercator(
        central_longitude=27.0,
        central_latitude=0.0,
        scale_factor=0.9996,
        false_easting=500000.0,
        false_northing=0.0,
        globe=ccrs.Globe(ellipse="GRS80"),
    )
    # map_proj = ccrs.AzimuthalEquidistant(
    #     central_longitude=lonlat[:, 0].mean(), central_latitude=lonlat[:, 1].mean()
    # )

    # Bin corner coordinates in map projection, calculated once per selected mask
    for radar in radars.values():
        for m in radar["masks"]:
            x, y = mask_bin_edges(m, radar["lonlatalt"])
            m["max_range"] = np.hypot(x, y).max()
        for m in radar["selected"]:
            x, y, m["outline_mask"] = mask_outline_grid(m, radar["lonlatalt"])
            pts = map_proj.transform_points(radar["crs"], x, y)
            m["map_x"], m["map_y"] = pts[..., 0], pts[..., 1]
        radar["max_range"] = max(m["max_range"] for m in radar["masks"])

    # Fixed colour per radar, independent of the dataset selection and of missing
    # mask files: assigned in alphabetical order over all requested radars
    for i, name in enumerate(sorted(mask_files)):
        if name in radars:
            radars[name]["color"] = RADAR_COLORS[i % len(RADAR_COLORS)]
    if len(mask_files) > len(RADAR_COLORS):
        print(f"Warning: more than {len(RADAR_COLORS)} radars, some outline colours are repeated")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for group, radar_masks in sorted(groups.items()):
        for members in radar_masks.values():
            members.sort(key=lambda m: m["task"])
        outpath = outdir / f"wtc_masks_{group.replace('*', 'X')}.png"
        plot_task_group(
            group, radar_masks, radars, turbine_lonlatalt[:, :2], map_proj, outpath, obstacle_info=obstacle_info
        )
        print(f"Wrote {outpath}")
