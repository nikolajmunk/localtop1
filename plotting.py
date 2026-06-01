
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from dataset_handling import HERE

rc_fonts = {
    "font.family": "serif",
    "text.usetex": True,
    'text.latex.preamble': r"""
        \usepackage{libertine}
        \usepackage[libertine]{newtxmath}
        """
}
plt.rcParams.update(rc_fonts)

def load_results_json(json_path):
    with open(json_path, "r") as f:
        results_data = json.load(f)

    eps_values = np.asarray(results_data["eps_values"], dtype=float)
    desired_p = float(results_data.get("P", 0.5))

    all_results = defaultdict(dict)
    all_styles = {}
    metadata = defaultdict(lambda: defaultdict(dict))
    dataset_params = {}

    for dataset_key, ds in results_data["datasets"].items():
        _ = dataset_key
        name = ds["dataset"]
        alpha = float(ds["alpha"])
        beta = float(ds["beta"])
        n = int(ds["n"])
        d = int(ds["d"])

        signature = (name, alpha, beta)
        dataset_params[signature] = (n, d, alpha, beta)

        styles = {}
        all_styles[signature] = styles

        for mechanism_name, mech in ds["mechanisms"].items():
            fnr = np.asarray(mech["fnr"], dtype=float)
            fpr = np.asarray(mech["fpr"], dtype=float)
            all_results[signature][mechanism_name] = (fnr, fpr)

            metadata[signature][mechanism_name] = {
                "m": mech.get("m", None),
                "tau": mech.get("tau", None),
            }

            if mechanism_name not in styles:
                styles[mechanism_name] = mech.get(
                    "style",
                    {
                        "color": f"C{len(styles)}",
                        "linestyle": "-." if mechanism_name == "Gaussian" else "-",
                    },
                )
            if not isinstance(styles[mechanism_name]["linestyle"], str):
                styles[mechanism_name]["linestyle"] = tuple(styles[mechanism_name]["linestyle"])

    return eps_values, desired_p, dataset_params, all_results, metadata, all_styles


def plot_results(
        eps_values, desired_p, dataset_info, all_results, metadata, all_styles, out_dir, show=False
    ):
    include_legend_in_all = True

    for i, (signature, params) in enumerate(dataset_info.items()):
        name, _, _ = signature
        n, d, alpha, beta = params

        fig, axes = _, (ax_close, ax_far) = plt.subplots(1, 2, figsize=(6, 3.5))

        ax_far.plot(0, 1, alpha=0)
        ax_close.axhline(1 - desired_p, color="gray", ls="--")
        ax_close.plot(0, 1 - desired_p, alpha=0)
        ax_close.annotate(
            r"$1\!-\!P$",
            xy=(1.0, 1 - desired_p),
            xycoords=("axes fraction", "data"),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            color="gray",
        )

        for mechanism_name, (fnr, fpr) in all_results[signature].items():
            info = metadata[signature][mechanism_name]
            style = all_styles[signature][mechanism_name]
            if mechanism_name.startswith("LT1"):
                display_name = fr"LT1 ($m={info['m']}, \tau={info['tau']}$)"
            else:
                display_name = mechanism_name

            ax_close.plot(eps_values, fnr, label=display_name, **style)
            ax_far.plot(eps_values, fpr, label=display_name, **style)

            for j, (ax, title, ylabel) in enumerate(
                zip(axes, ["False negatives", "False positives"], ["FNR", "FPR"])
            ):
                letter = chr(ord("a") + j)
                ax.set_title(f"({letter}) {title}", size=10)
                ax.set_xlabel(r"$\varepsilon$")
                ax.set_ylabel(ylabel)

        fig.suptitle(
            fr"\textsc{{{name}}}: $n={n}$, $d={d}$, $\alpha={alpha:.3g}$, "
            fr"$\beta={beta:.3g}$, $P={desired_p:.2g}$",
            y=0.93
        )

        if i == len(dataset_info) - 1 or include_legend_in_all:
            ref_ax = ax_close
            handles, labels = ref_ax.get_legend_handles_labels()
            ncols = 2
            if len(handles) > 1:
                handles.insert(len(handles)//2, handles.pop())
                labels.insert(len(labels)//2, labels.pop())
            legend = fig.legend(
                handles, labels, ncols=ncols,
                loc="lower center", bbox_to_anchor=(0.5, -0.02), columnspacing=0.8
            )
            fig.add_artist(legend)

        plt.tight_layout(rect=[0, 0.21, 1, 0.99])
        os.makedirs(out_dir, exist_ok=True)
        out_name = f"{name}_P{desired_p}_a{alpha:.3g}_b{beta:.3g}_results.pdf".replace(" ", "_")
        out_path = os.path.join(out_dir, out_name)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        plt.close()
        print(f"Plot saved: {out_path}")
