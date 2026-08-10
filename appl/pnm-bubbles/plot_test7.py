import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import FuncFormatter


# ============================================================
# Configuration
# ============================================================

rho_g = 1.156
rho_w = 983.19

base_path = Path("../../build-cmake/appl/pnm-bubbles")

pore_csv = (base_path
    / "pore_body_timeseries.csv")

event_csv = (base_path
    / "bubble_pore_events.csv")


selected_pores = [
    0,
    1,
    2,
    3,
    4,
    5,
]

bottom_pore = min(selected_pores)
top_pore = max(selected_pores)


# ============================================================
# Source configuration
# ============================================================

# Gas source column.
#
# Assumed units:
#
#     kg/s
#
GAS_SOURCE_COLUMN = "gasMassSource"


# Liquid source column.
#
# If None, the code searches for common names below.
#
# If you know the exact column name, it is better to write it
# explicitly here, e.g.
#
#     LIQUID_SOURCE_COLUMN = "wettingMassSource"
#
LIQUID_SOURCE_COLUMN = None


LIQUID_SOURCE_CANDIDATES = [
    "wettingMassSource",
    "waterMassSource",
    "liquidMassSource",
    "removedLiquidMassSource",
]


# True:
#
#     the liquid source uses the normal source-term sign
#     convention:
#
#         positive = added liquid
#         negative = removed liquid
#
#     Therefore:
#
#         mdot_removed = -mdot_w
#
#
# False:
#
#     the column already contains a positive magnitude
#     representing removed liquid.
#
LIQUID_SOURCE_IS_SIGNED = True


# gasMassSource and liquidMassSource are assumed to be rates.
#
# If they instead contain mass added/removed during one
# timestep, set the relevant flag to False.
#
GAS_SOURCE_IS_RATE = True
LIQUID_SOURCE_IS_RATE = True


# ============================================================
# Invasion criterion
# ============================================================

# "first":
#     first dissolved/invasion event
#
# "last":
#     last dissolved/invasion event
#
# Since we want the point where the whole network is treated
# as invaded, "last" is the more conservative choice.
#
INVASION_MODE = "last"

INVASION_EVENT = "dissolved"


# ============================================================
# Verification tolerances
# ============================================================

VOLUME_TOL = 1e-25
FLUX_TOL = 1e-20


# ============================================================
# Plot configuration
# ============================================================

events_to_plot = [
    # "created",
    # "changed_pore",
    # "changed_throat",
    # "merged",
    "dissolved",
    "exited",
]


pore_styles = {
    0: {
        "label": "Pore 1",
        "color": "C0",
        "marker": "o",
        "markersize": 6,
    },
    1: {
        "label": "Pore 2",
        "color": "C1",
        "marker": "s",
        "markersize": 5,
    },
    2: {
        "label": "Pore 2a",
        "color": "C5",
        "marker": "<",
        "markersize": 4,
    },
    3: {
        "label": "Pore 3",
        "color": "C2",
        "marker": "^",
        "markersize": 6,
    },
    4: {
        "label": "Pore 3a",
        "color": "C6",
        "marker": ">",
        "markersize": 4,
    },
    5: {
        "label": "Pore 4",
        "color": "C4",
        "marker": "v",
        "markersize": 6,
    },
}


event_styles = {
    "created": {
        "color": "k",
        "label": "Created bubble",
        "linestyle": ":",
        "marker": "none",
        "alpha": 0.6,
    },
    "changed_pore": {
        "color": "k",
        "label": "Changed pore",
        "linestyle": "-.",
        "marker": "none",
        "alpha": 0.6,
    },
    "changed_throat": {
        "color": "k",
        "label": "Changed throat",
        "linestyle": "--",
        "marker": "none",
        "alpha": 0.6,
    },
    "merged": {
        "color": "k",
        "label": "Merged",
        "linestyle": "-.",
        "marker": "none",
        "alpha": 0.2,
    },
    "dissolved": {
        "color": "k",
        "label": "Invaded",
        "linestyle": "--",
        "marker": "none",
        "alpha": 0.6,
    },
    "exited": {
        "color": "k",
        "label": "Exited",
        "linestyle": ":",
        "marker": "none",
        "alpha": 0.6,
    },
}


# ============================================================
# Helpers
# ============================================================

def valid_pore(value):
    return not pd.isna(value)


def add_to_pore(dataframe,
    step,
    pore,
    column,
    value,):
    if pore not in selected_pores:
        return

    mask = (    (dataframe["step"] == step)
        & (dataframe["poreDofIdx"] == pore)
    )

    dataframe.loc[
        mask,
        column,
    ] += value


def plot_events(ax, events):

    for _, ev in events.iterrows():

        style = event_styles.get(        ev["event"]
        )

        if style is None:
            continue

        ax.axvline(        ev["time"],
            linewidth=1.4,
            alpha=style["alpha"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            color=style["color"],
        )


def detect_liquid_source_column(dataframe):

    if LIQUID_SOURCE_COLUMN is not None:

        if (        LIQUID_SOURCE_COLUMN
            not in dataframe.columns
        ):
            raise RuntimeError(            f"Requested liquid source column "
                f"'{LIQUID_SOURCE_COLUMN}' was not found."
            )

        return LIQUID_SOURCE_COLUMN


    for candidate in LIQUID_SOURCE_CANDIDATES:

        if candidate in dataframe.columns:
            return candidate


    return None


def source_rates(step_rows,
    liquid_source_column,):
    """
    Compute

        Q_source
            = Q_gas_created
            - Q_liquid_removed

    in m3/s.

    Returns

        Q_source,
        Q_gas,
        Q_liquid_removed
    """

    source_rows = step_rows[
        step_rows["poreDofIdx"]
        == bottom_pore
    ]

    if source_rows.empty:

        return (        np.nan,
            np.nan,
            np.nan,
        )


    source_row = (    source_rows.iloc[0]
    )


    # ========================================================
    # Gas source
    # ========================================================

    if (    GAS_SOURCE_COLUMN
        not in source_row.index
    ):

        raise RuntimeError(        f"Gas source column "
            f"'{GAS_SOURCE_COLUMN}' "
            f"does not exist."
        )


    gas_value = float(    source_row[
            GAS_SOURCE_COLUMN
        ]
    )


    if GAS_SOURCE_IS_RATE:

        gas_mass_rate = (        gas_value
        )

    else:

        dt = float(        source_row["dt"]
        )

        if dt <= 0.0:

            return (            np.nan,
                np.nan,
                np.nan,
            )

        gas_mass_rate = (        gas_value
            / dt
        )


    gas_volume_rate = (    gas_mass_rate
        / rho_g
    )


    # ========================================================
    # Liquid removal
    # ========================================================

    if liquid_source_column is None:

        liquid_removed_volume_rate = 0.0

    else:

        liquid_value = float(        source_row[
                liquid_source_column
            ]
        )


        if LIQUID_SOURCE_IS_RATE:

            liquid_mass_value = (            liquid_value
            )

        else:

            dt = float(            source_row["dt"]
            )

            if dt <= 0.0:

                return (                np.nan,
                    np.nan,
                    np.nan,
                )

            liquid_mass_value = (            liquid_value
                / dt
            )


        if LIQUID_SOURCE_IS_SIGNED:

            # Normal source convention:
            #
            # negative liquid source means liquid removal.
            #
            liquid_removed_mass_rate = max(            -liquid_mass_value,
                0.0,
            )

        else:

            # Column already stores a positive removal rate.
            #
            liquid_removed_mass_rate = max(            liquid_mass_value,
                0.0,
            )


        liquid_removed_volume_rate = (        liquid_removed_mass_rate
            / rho_w
        )


    # ========================================================
    # Net volumetric source
    # ========================================================

    Q_source = (    gas_volume_rate
        - liquid_removed_volume_rate
    )


    return (    Q_source,
        gas_volume_rate,
        liquid_removed_volume_rate,
    )


# ============================================================
# Load
# ============================================================

df = pd.read_csv(pore_csv)

events_all_raw = pd.read_csv(event_csv)


df = df.sort_values([
        "poreDofIdx",
        "time",
    ])


events_all_raw = (events_all_raw
    .sort_values("time"))


# ============================================================
# Detect liquid source column
# ============================================================

liquid_source_column = (detect_liquid_source_column(    df
    ))


print()
print("=" * 90)
print("Source configuration")
print("=" * 90)

print(f"Gas source column     : "
    f"{GAS_SOURCE_COLUMN}")

if liquid_source_column is None:

    print(    "Liquid source column  : "
        "NOT FOUND"
    )

    print(    "WARNING: liquid-removal "
        "correction will therefore be zero."
    )

    print(    "Available source-like columns:"
    )

    for col in df.columns:

        if (        "source"
            in col.lower()
        ):

            print(            f"    {col}"
            )

else:

    print(    f"Liquid source column  : "
        f"{liquid_source_column}"
    )

    print(    f"Liquid source signed  : "
        f"{LIQUID_SOURCE_IS_SIGNED}"
    )


# ============================================================
# Filter data
# ============================================================

df = df[
    df["step"] > 1
].copy()


events_all = events_all_raw[
    events_all_raw["step"] > 1
].copy()


df = df[
    df["poreDofIdx"]
    .isin(selected_pores)
].copy()


events_all = events_all[
    events_all["fromPore"].isin(    selected_pores
    )
    | events_all["toPore"].isin(    selected_pores
    )
    | (    events_all["event"]
        == "merged"
    )
    | (    events_all["event"]
        == "dissolved"
    )
    | (    events_all["event"]
        == "exited"
    )
].copy()


events = events_all[
    events_all["event"].isin(    events_to_plot
    )
].copy()


plotted_event_types = [
    event
    for event
    in events_to_plot
    if event
    in set(    events["event"]
    )
]


# ============================================================
# Logged continuum quantities
# ============================================================

df["wettingFlux"] = (df["wettingFluxIn"]
    - df["wettingFluxOut"])


# Actual PNM continuum net non-wetting flux.
#
df["continuumNonWettingFlux"] = (df["nonWettingFluxNet"])


# ============================================================
# Determine invasion point
# ============================================================

invasion_events = (events_all_raw[
        events_all_raw["event"]
        == INVASION_EVENT
    ]
    .sort_values("step"))


if invasion_events.empty:

    invasion_step = None
    invasion_time = None

    print()
    print(    "No invasion event found."
    )


else:

    if INVASION_MODE == "first":

        invasion_event = (        invasion_events.iloc[0]
        )

    elif INVASION_MODE == "last":

        invasion_event = (        invasion_events.iloc[-1]
        )

    else:

        raise ValueError(        "INVASION_MODE must be "
            "'first' or 'last'."
        )


    invasion_step = int(    invasion_event["step"]
    )

    invasion_time = float(    invasion_event["time"]
    )


    print()
    print("=" * 90)
    print("Simple continuum verification model")
    print("=" * 90)

    print(    f"Invasion mode : "
        f"{INVASION_MODE}"
    )

    print(    f"Invasion step : "
        f"{invasion_step}"
    )

    print(    f"Invasion time : "
        f"{invasion_time*1e3:.3f} ms"
    )


# ============================================================
# Simple analytical continuum flux
# ============================================================

# Default:
#
# before invasion -> zero everywhere.
#
df[
    "analyticalContinuumFlux"
] = 0.0


df[
    "analyticalGasVolumeRate"
] = 0.0


df[
    "analyticalLiquidRemovedRate"
] = 0.0


df[
    "analyticalNetSourceRate"
] = 0.0


for step, step_rows in (df.groupby("step")):

    # ========================================================
    # Before invasion:
    #
    # continuum is entirely wetting saturated.
    #
    # Q_n = 0
    # ========================================================

    if (    invasion_step is None
        or step < invasion_step
    ):

        continue


    # ========================================================
    # After network invasion:
    #
    # Q_source
    #     = created gas volume rate
    #     - removed liquid volume rate
    # ========================================================

    (    Q_source,
        Q_gas,
        Q_liquid_removed,
    ) = source_rates(    step_rows,
        liquid_source_column,
    )


    if not np.isfinite(    Q_source
    ):

        continue


    df.loc[
        step_rows.index,
        "analyticalGasVolumeRate",
    ] = Q_gas


    df.loc[
        step_rows.index,
        "analyticalLiquidRemovedRate",
    ] = Q_liquid_removed


    df.loc[
        step_rows.index,
        "analyticalNetSourceRate",
    ] = Q_source


    # ========================================================
    # nonWettingFluxNet is a NET PORE BALANCE.
    #
    # Therefore:
    #
    # source pore:
    #     -Q_source
    #
    # interior pores:
    #      0
    #
    # outlet:
    #     +Q_source
    # ========================================================

    df.loc[
        step_rows.index,
        "analyticalContinuumFlux",
    ] = 0.0


    add_to_pore(    df,
        step,
        bottom_pore,
        "analyticalContinuumFlux",
        -Q_source,
    )


    add_to_pore(    df,
        step,
        top_pore,
        "analyticalContinuumFlux",
        Q_source,
    )


# ============================================================
# Print source-rate diagnostic
# ============================================================

if invasion_step is not None:

    post_invaded = df[
        df["step"]
        >= invasion_step
    ]


    print()
    print(    "Post-invasion volumetric "
        "source-rate diagnostic:"
    )

    print(    "step | time [ms] | "
        "Qgas [m3/s] | "
        "Qliquid_removed [m3/s] | "
        "Qnet [m3/s]"
    )

    print(    "-" * 95
    )


    for step, rows_step in (    post_invaded.groupby("step")
    ):

        source_row = rows_step[
            rows_step["poreDofIdx"]
            == bottom_pore
        ]

        if source_row.empty:
            continue


        source_row = (        source_row.iloc[0]
        )


        print(        f"{int(step):4d} | "
            f"{source_row['time']*1e3:9.3f} | "
            f"{source_row['analyticalGasVolumeRate']:12.6e} | "
            f"{source_row['analyticalLiquidRemovedRate']:22.6e} | "
            f"{source_row['analyticalNetSourceRate']:12.6e}"
        )


# ============================================================
# Analytical bubble-volume reconstruction
# ============================================================

first_step = (df["step"].min())


current_volume = {}


for pore in selected_pores:

    d0 = df[
        (df["step"] == first_step)
        & (        df["poreDofIdx"]
            == pore
        )
    ]


    current_volume[pore] = (    0.0
        if d0.empty
        else float(        d0[
                "bubbleVolume"
            ]
            .iloc[0]
        )
    )


df[
    "analyticalBubbleVolume"
] = np.nan


plotted_steps = sorted(df["step"].unique())


skip_source_steps = set(plotted_steps[:1])


for step in plotted_steps:

    step_rows = df[
        df["step"]
        == step
    ]


    step_events = events_all[
        events_all["step"]
        == step
    ]


    # ========================================================
    # Bubble growth
    # ========================================================

    if (    step
        not in skip_source_steps
    ):

        for _, row in (        step_rows.iterrows()
        ):

            pore = int(            row["poreDofIdx"]
            )


            if (            pore
                not in current_volume
            ):

                continue


            added_volume = (            row[
                    "bubbleInjectedGasMass"
                ]
                / rho_g
            )


            current_volume[
                pore
            ] += added_volume


    # ========================================================
    # Bubble events
    # ========================================================

    for _, ev in (    step_events.iterrows()
    ):

        event = ev[
            "event"
        ]


        # ----------------------------------------------------
        # Bubble changes pore
        # ----------------------------------------------------

        if event == "changed_pore":

            if (            not valid_pore(                ev["fromPore"]
                )
                or not valid_pore(                ev["toPore"]
                )
            ):

                continue


            from_pore = int(            ev["fromPore"]
            )

            to_pore = int(            ev["toPore"]
            )

            volume = float(            ev["volume"]
            )


            if (            from_pore
                in current_volume
            ):

                current_volume[
                    from_pore
                ] -= volume


            if (            to_pore
                in current_volume
            ):

                current_volume[
                    to_pore
                ] += volume


        # ----------------------------------------------------
        # Bubble dissolves / leaves particle representation
        # ----------------------------------------------------

        elif event in [
            "dissolved",
            "exited",
        ]:

            if not valid_pore(            ev["fromPore"]
            ):

                continue


            from_pore = int(            ev["fromPore"]
            )

            volume = float(            ev["volume"]
            )


            if (            from_pore
                in current_volume
            ):

                current_volume[
                    from_pore
                ] -= volume


        # ----------------------------------------------------
        # Bubble merging
        # ----------------------------------------------------

        elif event == "merged":

            if (            not valid_pore(                ev["fromPore"]
                )
                or not valid_pore(                ev["toPore"]
                )
            ):

                continue


            from_pore = int(            ev["fromPore"]
            )

            to_pore = int(            ev["toPore"]
            )

            volume = float(            ev["volume"]
            )


            if (            from_pore
                in current_volume
            ):

                current_volume[
                    from_pore
                ] -= volume


            if (            to_pore
                in current_volume
            ):

                current_volume[
                    to_pore
                ] += volume


    # ========================================================
    # Remove tiny roundoff
    # ========================================================

    for pore in current_volume:

        if (        abs(            current_volume[pore]
            )
            < 1e-30
        ):

            current_volume[
                pore
            ] = 0.0


    # ========================================================
    # Store
    # ========================================================

    for pore, volume in (    current_volume.items()
    ):

        mask = (        (df["step"] == step)
            & (            df["poreDofIdx"]
                == pore
            )
        )


        df.loc[
            mask,
            "analyticalBubbleVolume",
        ] = volume


# ============================================================
# Bubble-volume deviation
# ============================================================

volume_rows = df[
    (    df["bubbleVolume"].abs()
        > VOLUME_TOL
    )
    | (    df[
            "analyticalBubbleVolume"
        ]
        .abs()
        > VOLUME_TOL
    )
].copy()


volume_rows[
    "volumeError"
] = (volume_rows[
        "bubbleVolume"
    ]
    - volume_rows[
        "analyticalBubbleVolume"
    ])


volume_rows[
    "volumeErrorPercent"
] = np.where(volume_rows[
        "bubbleVolume"
    ]
    .abs()
    > VOLUME_TOL,

    100.0
    * volume_rows[
        "volumeError"
    ]
    .abs()
    / volume_rows[
        "bubbleVolume"
    ]
    .abs(),

    np.nan,)


# ============================================================
# Continuum-flux deviation
# ============================================================

df[
    "continuumFluxError"
] = (df[
        "continuumNonWettingFlux"
    ]
    - df[
        "analyticalContinuumFlux"
    ])


df[
    "continuumFluxErrorPercent"
] = np.where(df[
        "analyticalContinuumFlux"
    ]
    .abs()
    > FLUX_TOL,

    100.0
    * df[
        "continuumFluxError"
    ]
    .abs()
    / df[
        "analyticalContinuumFlux"
    ]
    .abs(),

    np.nan,)


flux_rows = df[
    (    df[
            "continuumNonWettingFlux"
        ]
        .abs()
        > FLUX_TOL
    )
    | (    df[
            "analyticalContinuumFlux"
        ]
        .abs()
        > FLUX_TOL
    )
].copy()


# ============================================================
# Print concise verification summaries
# ============================================================

print()
print("=" * 100)
print("Verification summary")
print("=" * 100)


if not volume_rows.empty:

    worst_volume_row = (    volume_rows.loc[
            volume_rows[
                "volumeError"
            ]
            .abs()
            .idxmax()
        ]
    )


    print(    "Largest bubble-volume deviation:"
    )

    print(    f"  pore = "
        f"{int(worst_volume_row['poreDofIdx'])}"
    )

    print(    f"  step = "
        f"{int(worst_volume_row['step'])}"
    )

    print(    f"  time = "
        f"{worst_volume_row['time']*1e3:.3f} ms"
    )

    print(    f"  |error| = "
        f"{abs(worst_volume_row['volumeError']):.6e} m3"
    )


if not flux_rows.empty:

    worst_flux_row = (    flux_rows.loc[
            flux_rows[
                "continuumFluxError"
            ]
            .abs()
            .idxmax()
        ]
    )


    print()
    print(    "Largest continuum-flux deviation:"
    )

    print(    f"  pore = "
        f"{int(worst_flux_row['poreDofIdx'])}"
    )

    print(    f"  step = "
        f"{int(worst_flux_row['step'])}"
    )

    print(    f"  time = "
        f"{worst_flux_row['time']*1e3:.3f} ms"
    )

    print(    f"  numerical = "
        f"{worst_flux_row['continuumNonWettingFlux']:.6e} m3/s"
    )

    print(    f"  analytical = "
        f"{worst_flux_row['analyticalContinuumFlux']:.6e} m3/s"
    )

    print(    f"  |error| = "
        f"{abs(worst_flux_row['continuumFluxError']):.6e} m3/s"
    )


# ============================================================
# Plot
# ============================================================

fig, axes = plt.subplots(2,
    1,
    figsize=(8, 5),
    sharex=True,
    gridspec_kw={
        "height_ratios": [
            1.0,
            0.8,
        ]
    },)


# ============================================================
# Panel 1:
# continuum non-wetting flux
# ============================================================

ax = axes[0]


for pore in selected_pores:

    d = df[
        df["poreDofIdx"]
        == pore
    ]


    style = pore_styles[
        pore
    ]


    color = style[
        "color"
    ]


    marker = style[
        "marker"
    ]


    # Numerical PNM solution.
    ax.plot(    d["time"],
        d[
            "continuumNonWettingFlux"
        ],
        marker=marker,
        markersize=style[
            "markersize"
        ],
        linestyle="none",
        color=color,
    )


    # Simple analytical estimate.
    ax.plot(    d["time"],
        d[
            "analyticalContinuumFlux"
        ],
        linestyle="--",
        linewidth=1.7,
        color=color,
    )


plot_events(ax,
    events,)


# ============================================================
# Panel 2:
# bubble volume
# ============================================================

ax = axes[1]


for pore in selected_pores:

    d = df[
        df["poreDofIdx"]
        == pore
    ]


    style = pore_styles[
        pore
    ]


    color = style[
        "color"
    ]


    marker = style[
        "marker"
    ]


    # Numerical particle volume.
    ax.plot(    d["time"],
        d[
            "bubbleVolume"
        ],
        marker=marker,
        markersize=style[
            "markersize"
        ],
        linestyle="none",
        color=color,
    )


    # Reconstructed volume.
    ax.plot(    d["time"],
        d[
            "analyticalBubbleVolume"
        ],
        linestyle="--",
        linewidth=1.7,
        color=color,
    )


plot_events(ax,
    events,)


# ============================================================
# Axes
# ============================================================

axes[-1].xaxis.set_major_formatter(FuncFormatter(    lambda x, pos:
        f"{1e3*x:.0f}"
    ))


axes[-1].set_xlabel(r"Time [$\mathrm{ms}$]",
    fontsize=12,)


axes[0].set_ylabel(r"Non-wetting net flux "
    r"[$\mathrm{m}^3/\mathrm{s}$]",
    fontsize=12,)


axes[1].set_ylabel(r"Bubble volume "
    r"[$\mathrm{m}^3$]",
    fontsize=12,)


axes[-1].set_xlim(0.0,
    0.034,)


axes[0].set_ylim(-4e-10,
    4e-10,)


axes[1].set_ylim(0.0,
    1.8e-12,)


for ax in axes:

    ax.spines[
        [
            "top",
            "right",
        ]
    ].set_visible(    False
    )


    ax.tick_params(    axis="both",
        which="major",
        labelsize=12,
    )


    ax.tick_params(    axis="both",
        which="minor",
        labelsize=12,
    )


# ============================================================
# Pore / numerical-analytical handles
# ============================================================

combined_handles = []


for pore, style in (pore_styles.items()):

    if pore not in selected_pores:
        continue


    marker_handle = Line2D(    [0],
        [0],
        color=style["color"],
        marker=style["marker"],
        linestyle="none",
        markersize=6.5,
    )


    line_handle = Line2D(    [0],
        [0],
        color=style["color"],
        linestyle="--",
        linewidth=2.0,
    )


    combined_handles.append(    (        (            marker_handle,
                line_handle,
            ),
            style["label"],
        )
    )


handles = [
    h
    for h, _
    in combined_handles
]


labels = [
    label
    for _, label
    in combined_handles
]


combined_legend = (axes[0].legend(    handles[::-1],
        labels[::-1],
        handler_map={
            tuple:
            HandlerTuple(ndivide=None)
        },
        loc="upper right",
        bbox_to_anchor=(1.0, 1.1),
        fontsize=12,
        handlelength=4.0,
    ))


axes[0].add_artist(combined_legend)


# ============================================================
# Event legend
# ============================================================

event_handles = [
    Line2D(    [0],
        [0],
        linestyle=event_styles[
            event
        ]["linestyle"],
        marker=event_styles[
            event
        ]["marker"],
        color=event_styles[
            event
        ]["color"],
        alpha=0.9,
        label=event_styles[
            event
        ]["label"],
    )

    for event
    in plotted_event_types

    if event
    in event_styles
]


events_legend = (axes[1].legend(
        handles=event_handles,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.1),
        ncol=1,
        fontsize=12,
        handlelength=2,
    ))


axes[1].add_artist(events_legend)


# ============================================================
# Save
# ============================================================

plt.tight_layout()


plt.savefig("/mnt/c/Users/Kristoffer/Pictures/paper2/"
    "plot_test7.png",
    dpi=300,)


plt.show()