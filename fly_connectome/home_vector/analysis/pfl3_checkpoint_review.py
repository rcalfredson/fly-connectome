"""Review frozen closed-loop checkpoint picks on returns and prescribed paths."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
from statistics import mean, median

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from ..__main__ import begin, fail, finish
from ..data import digest, verify_bundle
from ..resume import scheduled_checkpoint_name
from . import pfl3_checkpoint_validation, pfl3_decoded_return, pfl3_steering, vdeltae_readout
from .pfl3_checkpoint_confirmation import CONFIRMATION_STARTS, read_csv, read_selection
from .pfl3_checkpoint_validation import candidates, evaluate
from .pfl3_decoded_return import load_return_network, return_trials
from .pfl3_steering import ARRIVAL_RADIUS_MM, GOAL_DISTANCE_MM
from .reliable_evaluation import csv_rows
from .vdeltae_readout import DESIGNS, replay, score_rows, loop_shifts


@torch.inference_mode()
def review_checkpoint(job):
    training, update, number, baseline_suites, plot_paths = job
    score, trials = evaluate((training, update, number, "comparison", CONFIRMATION_STARTS))
    successful = [row["distance_ratio"] for row in trials if row["arrived"]]
    score.update(near_direct=sum(v < 1.1 for v in successful),
                 intermediate=sum(1.1 <= v < 1.5 for v in successful),
                 circuitous=sum(v >= 1.5 for v in successful))
    network, circuit, dt, checkpoint = load_return_network(training, number)
    if checkpoint["checkpoint_sha256"] != score["checkpoint_sha256"]:
        raise ValueError("Prescribed replay and return evaluation loaded different checkpoints.")
    time, headings, _, targets, predictions = replay(network.eval(), circuit, dt, DESIGNS["test"])
    prescribed = [dict(training=str(training), update=update, **row) for row in
                  score_rows(time, DESIGNS["test"], headings, targets, {"checkpoint": predictions})]
    baseline = {}
    for suite, starts in baseline_suites.items():
        baseline[suite], _ = evaluate((training, update, number, suite, starts))

    paths = {}
    if plot_paths:
        references = {(row["bearing_deg"], row["heading_error_deg"]): row for row in trials}
        for bearing, error, walks in return_trials(network, circuit, dt, *CONFIRMATION_STARTS):
            decoded = walks["decoded"]
            reference = references[bearing, error]
            if (bool(decoded[-1]["reached_goal"]) != reference["arrived"]
                    or min(r["distance_mm"] for r in decoded) != reference["closest_approach_mm"]
                    or decoded[-1]["time_s"] / walks["exact"][-1]["time_s"] != reference["distance_ratio"]):
                raise ValueError("Plot replay differs from the scored return.")
            angle = np.deg2rad(bearing)
            rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            paths[bearing, error] = (np.array([(r["x_mm"], r["y_mm"]) for r in decoded]) @ rotation,
                                     reference["arrived"])
            time = np.array([row["time_s"] for row in decoded])
            xy = np.array([(row["x_mm"],row["y_mm"]) for row in decoded])
            goal = np.array([decoded[0]["goal_x_mm"],decoded[0]["goal_y_mm"]])
            centers, shifts = {}, []
            for start, middle, end, shift in loop_shifts(decoded):
                i,j,k = np.searchsorted(time,[start,middle,end])
                centers[start,middle] = xy[i:j].mean(axis=0)
                centers[middle,end] = xy[j:k].mean(axis=0)
                shifts.append(float(np.linalg.norm(shift)))
            reference.update(late_loop_pairs=len(shifts),
                             median_loop_center_distance_mm=median(float(np.linalg.norm(c-goal))
                                                                  for c in centers.values()) if centers else None,
                             median_loop_center_shift_mm=median(shifts) if shifts else None)
        score.update(arrivals_with_late_loops=sum(r["arrived"] and r["late_loop_pairs"] > 0 for r in trials),
                     misses_with_late_loops=sum(not r["arrived"] and r["late_loop_pairs"] > 0 for r in trials))
    return score, trials, prescribed, baseline, paths


def plot_checkpoints(output, validation, picked, seeds):
    groups = sorted(set(seeds.values()))
    fig, axes = plt.subplots(len(groups), 1, figsize=(9.8, 3.4 * len(groups)),
                            sharex=True, sharey=True, squeeze=False, layout="constrained")
    for ax, seed in zip(axes[:, 0], groups, strict=True):
        for training in (name for name in seeds if seeds[name] == seed):
            rows = sorted((r for r in validation if r["training"] == training), key=lambda r: int(r["update"]))
            label = re.sub(r"-seed\d+-u\d+$", "", Path(training).name)
            line, = ax.plot([int(r["update"]) for r in rows], [int(r["arrivals"]) for r in rows],
                            marker="o", ms=3, label=label)
            selected = next(r for r in rows if int(r["update"]) == picked[training])
            ax.scatter(int(selected["update"]), int(selected["arrivals"]), s=105, facecolors="none",
                       edgecolors=line.get_color(), zorder=4)
        ax.set(title=f"Fine-tuning seed {seed}", ylabel="Validation arrivals")
        ax.grid(alpha=.22)
        ax.legend(frameon=False, fontsize=8)
    axes[-1, 0].set_xlabel("Fine-tuning update")
    fig.suptitle("Saved checkpoints · rings mark the walked-distance selection")
    fig.savefig(output / "checkpoint_sweep.png", dpi=170)
    plt.close(fig)


def plot_returns(output, seed, cases):
    bearings, errors = CONFIRMATION_STARTS
    colors = ["#284caa", "#1b8076", "#394052", "#b35e14", "#9a3e83", "#8a2530"]
    with PdfPages(output / f"matched_returns_seed-{seed}.pdf") as pdf:
        for start in range(0, len(bearings), 4):
            fig, axes = plt.subplots(4, len(cases), figsize=(4.0 * len(cases), 11.5), squeeze=False,
                                     layout="constrained")
            fig.set_layout_engine("constrained", rect=(.02,.09,.96,.80), hspace=.13)
            fig.suptitle(f"Seed {seed} · 96 comparison starts · page {start//4+1} of 4", fontsize=15, y=.98)
            fig.text(.5,.94,"Matched scales within each row · goal rotated to (4, 0)", ha="center", fontsize=10)
            for i, bearing in enumerate(bearings[start:start+4]):
                points = [case[2][bearing, error][0] for case in cases for error in errors]
                low = np.minimum(np.vstack(points).min(axis=0), (0., -ARRIVAL_RADIUS_MM)) - .25
                high = np.maximum(np.vstack(points).max(axis=0), (GOAL_DISTANCE_MM+ARRIVAL_RADIUS_MM, ARRIVAL_RADIUS_MM)) + .25
                for ax, (name, update, paths) in zip(axes[i], cases, strict=True):
                    arrivals = 0
                    for error, color in zip(errors, colors, strict=True):
                        xy, arrived = paths[bearing, error]
                        arrivals += arrived
                        ax.plot(*xy.T, color=color, lw=1.05, ls="-" if arrived else "--")
                        ax.scatter(*xy[-1], color=color, s=14, marker="o" if arrived else "x")
                    ax.scatter(0,0,s=15,marker="s",color="#252b36")
                    ax.add_patch(Circle((GOAL_DISTANCE_MM,0.),ARRIVAL_RADIUS_MM,fill=False,color="#252b36"))
                    ax.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),aspect="equal")
                    ax.grid(alpha=.18)
                    ax.tick_params(labelsize=8)
                    caption=f"{bearing:g}° goal bearing · {arrivals}/{len(errors)} arrivals"
                    if i==0:
                        caption=f"{name} · Update {update}\n"+caption
                    ax.set_title(caption,fontsize=9)
            legend = [Line2D([0],[0],color=c,label=f"{e:+}°") for e,c in zip(errors,colors,strict=True)]
            legend.extend([Line2D([0],[0],color="#414a56",label="Arrived"),
                           Line2D([0],[0],color="#414a56",ls="--",label="Missed")])
            fig.supxlabel("Position relative to start (mm)",fontsize=10)
            fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.5,.015),ncols=4,frameon=False,fontsize=9)
            pdf.savefig(fig)
            plt.close(fig)


def run(selections, output, workers=1, baseline=None, baseline_update=None, trajectory_plots=False):
    if workers < 1 or (baseline_update is not None and (baseline is None or baseline_update < 1)):
        raise ValueError("Provide at least one worker and a baseline training run to select a baseline update.")
    sources = [Path(p).resolve() for p in selections]
    if not sources or len(sources) != len(set(sources)):
        raise ValueError("Provide distinct selection bundles.")
    inputs = {str(path): digest(path / "manifest.json") for path in sources}
    training_hashes, picks, validation, benchmarks = {}, {}, [], {}
    suites = None
    for path in sources:
        manifest = verify_bundle(path)
        settings = manifest["settings"]
        if suites is not None and suites != settings["suites"]:
            raise ValueError("Selection bundles must use the same validation and benchmark starts.")
        suites = settings["suites"]
        grid = settings.get("validation_grid", "standard")
        selected = read_selection(path, manifest, grid)
        if set(training_hashes) & settings["training_manifest_sha256"].keys():
            raise ValueError("A training run appears in more than one selection bundle.")
        training_hashes.update(settings["training_manifest_sha256"])
        picks.update(selected)
        validation.extend(read_csv(path / "validation_checkpoint_scores.csv"))
        benchmarks.update({(r["training"],r["rule"]):r for r in read_csv(path / "selection_comparison.csv")})
    if any((training,"walked_distance") not in picks for training in training_hashes):
        raise ValueError("Require selections that include the walked-distance rule.")
    seeds, numbers, scheduled_updates = {}, {}, {}
    for training, sha in training_hashes.items():
        path = Path(training)
        manifest = verify_bundle(path)
        if digest(path / "manifest.json") != sha:
            raise ValueError(f"Training changed since selection: {training}")
        seeds[training] = manifest["settings"]["seed"]
        numbers[training] = dict(candidates(path, manifest))
        scheduled_updates[training] = {
            update for update in numbers[training] if scheduled_checkpoint_name(update) in manifest["artifacts"]
        }
    baseline_id = None
    if baseline is not None:
        path = Path(baseline).resolve()
        baseline_id = str(path)
        if baseline_id in training_hashes:
            raise ValueError("Baseline must be distinct from selected training runs.")
        manifest = verify_bundle(path)
        available = dict(candidates(path, manifest))
        update = next(iter(available)) if baseline_update is None else baseline_update
        number = None if baseline_update is None else baseline_update
        name = "best.pt" if number is None else scheduled_checkpoint_name(number)
        if name not in manifest["artifacts"]:
            raise ValueError(f"Baseline checkpoint {name} is unavailable.")
        picks[baseline_id,"starting_checkpoint"] = (update,manifest["artifacts"][name])
        numbers[baseline_id] = {update:number}
        training_hashes[baseline_id] = digest(path / "manifest.json")
    jobs, expected = {}, {}
    for (training, rule), (update, sha) in picks.items():
        key = training, update
        if expected.setdefault(key,sha) != sha:
            raise ValueError(f"Selection rules disagree on checkpoint identity: {key}")
        plot_paths = trajectory_plots and (training == baseline_id or picks[training,"walked_distance"][0] == update)
        jobs[key] = (Path(training), update, numbers[training][update], suites if training == baseline_id else {}, plot_paths)
    output, record = begin(output,"home_vector_pfl3_checkpoint_review_v1",
                           selection_manifest_sha256=inputs,training_manifest_sha256=training_hashes,
                           starts=CONFIRMATION_STARTS,design=DESIGNS["test"],
                           picks=[dict(training=t,rule=r,update=u,checkpoint_sha256=s) for (t,r),(u,s) in picks.items()],
                           trajectory_plots=trajectory_plots)
    record["analysis_sha256"] = {Path(file).name:digest(file) for file in (
        __file__,pfl3_checkpoint_validation.__file__,pfl3_decoded_return.__file__,
        pfl3_steering.__file__,vdeltae_readout.__file__,
    )}
    torch.set_num_threads(1)
    try:
        with ProcessPoolExecutor(max_workers=workers,initializer=torch.set_num_threads,initargs=(1,)) as pool:
            results = list(pool.map(review_checkpoint,jobs.values()))
        evaluated, trials, prescribed = {}, [], []
        for score, returns, replays, base_scores, paths in results:
            key = score["training"],score["update"]
            if score["checkpoint_sha256"] != expected[key]:
                raise ValueError(f"Review used a different checkpoint from selection: {key}")
            evaluated[key] = (score,base_scores,paths)
            trials.extend(returns)
            prescribed.extend(replays)
        comparison = []
        for (training,rule),(update,_) in picks.items():
            score,base_scores,_ = evaluated[training,update]
            if training == baseline_id:
                counts = dict(validation_arrivals=base_scores["validation"]["arrivals"],
                              benchmark_arrivals=base_scores["benchmark"]["arrivals"])
            else:
                meta = benchmarks[training,rule]
                counts = dict(validation_arrivals=int(meta["validation_arrivals"]),
                              benchmark_arrivals=int(meta["benchmark_arrivals"]))
            path_score = next(r for r in prescribed if r["training"]==training and r["update"]==update
                              and r["turn_deg_s"]=="all")
            scheduled = [int(r["arrivals"]) for r in validation if r["training"]==training
                         and int(r["update"]) in scheduled_updates.get(training,())]
            comparison.append(dict(rule=rule,seed=seeds.get(training),**counts,**score,
                                   mean_scheduled_validation_arrivals=mean(scheduled) if scheduled else None,
                                   prescribed_bearing_median_deg=path_score["median_angle_error_deg"],
                                   prescribed_vector_rmse_mm=path_score["vector_rmse_mm"]))
        csv_rows(output/"selection_comparison.csv",comparison)
        csv_rows(output/"return_trials.csv",trials)
        csv_rows(output/"prescribed_replay_scores.csv",prescribed)
        plot_checkpoints(output,validation,{t:picks[t,"walked_distance"][0] for t in seeds},seeds)
        if trajectory_plots:
            for seed in sorted(set(seeds.values())):
                cases=[]
                for training in ([baseline_id] if baseline_id else []) + [t for t in seeds if seeds[t]==seed]:
                    update=picks[training,"starting_checkpoint" if training==baseline_id else "walked_distance"][0]
                    label="Starting checkpoint" if training==baseline_id else re.sub(r"-seed\d+-u\d+$","",Path(training).name)
                    cases.append((label,update,evaluated[training,update][2]))
                plot_returns(output,seed,cases)
        for name,sha in {**inputs,**training_hashes}.items():
            verify_bundle(name)
            if digest(Path(name)/"manifest.json") != sha:
                raise ValueError(f"Input changed during review: {name}")
        finish(output,record)
    except Exception as error:
        fail(output,record,error)
        raise
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection",type=Path,nargs="+")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--baseline-update",type=int)
    parser.add_argument("--trajectory-plots",action="store_true",help="Also render all 96 returns for the walked-distance picks.")
    args=parser.parse_args()
    run(args.selection,args.output,args.workers,args.baseline,args.baseline_update,args.trajectory_plots)


if __name__=="__main__":
    main()
