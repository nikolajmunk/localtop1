#%%
import gc
import os
import numpy as np
np.random.seed(42)
from scipy.stats import norm
from ann import M_IP, ANNDataStructure, Gaussian, compute_innerproducts, m_from_n
from input_generators import random_gaussian_vectors
from dataset_handling import HERE, load_dataset, load_sms, load_adversarial
from collections import defaultdict
import time
import json

DEFAULT_NUM_RUMS = 3
DEFAULT_TPR = 0.75
DEFAULT_EPS_VALS = np.array(np.linspace(0, 10, 15))
DEFAULT_EPS_VALS[0] = 0.001

def make_config(n, linear_range=(1,4), sublinear_range=(1,4), sublinear_factor=0.8):
    lin = [(m_from_n(n, tau, 1), tau, '-') for tau in range(*linear_range)]
    sub = [(m_from_n(n, tau, sublinear_factor), tau, (0,(7,2))) for tau in range(*sublinear_range)]
    return lin + sub

def evaluate(ds : ANNDataStructure, queries, sims_all, alpha, beta, search_threshold):

    true_close = [int(np.sum(ip >= alpha)) for ip in sims_all]
    true_far = [int(np.sum(ip < beta)) for ip in sims_all]
    query_results = [ds.query(q, search_threshold) for q in queries]
    query_counts = [len(res) for res in query_results]

    def false_negatives(cnt, sim, actual):
        if cnt == 0:
            return 0
        close = int(np.sum(sim >= alpha))
        return (actual - close) / actual
    
    def false_positives(cnt, sim, actual):
        if cnt == 0:
            return 0
        far = int(np.sum(sim < beta))
        return 1 - (actual - far) / actual

    fnrs = []
    fprs = []
    for qa, ip, a, b in zip(query_results, sims_all, true_close, true_far):
        cnt = len(qa)
        sim = ip[np.array([*qa], dtype=int)]
        fnr = false_negatives(cnt, sim, a)
        fpr = false_positives(cnt, sim, b)
        fnrs.append(fnr)
        fprs.append(fpr)

    return (query_results, query_counts, fnrs, fprs)

def sweep(
        ds_factory, eps_values, threshold, queries, sims_all, alpha, beta,
        agg=np.mean, label=""
    ):
    fnrs, fprs = [], []
    for i, eps in enumerate(eps_values):
        print(
            f"  {label} {i+1}/{len(eps_values)} (eps={eps:.1f})",
            end="\r",
            flush=True,
        )
        ds = ds_factory(eps)
        current_threshold = threshold(ds) if callable(threshold) else threshold
        _, _, fnr_list, fpr_list = evaluate(ds, queries, sims_all, alpha, beta, current_threshold)
        fnrs.append(agg(fnr_list))
        fprs.append(agg(fpr_list))
    print()
    return np.array(fnrs), np.array(fprs)

adversarial = lambda alpha, beta, d: lambda: load_adversarial(alpha, beta, n=100_000, d=d)
datasets = [load_sms, adversarial(0.5, 0.3, 16), adversarial(0.9, 0.5, 16)]

def run_experiment(
        num_runs=DEFAULT_NUM_RUMS, tpr=DEFAULT_TPR, eps_vals=DEFAULT_EPS_VALS, dataset_loaders=None
    ):
    all_results = defaultdict(dict)
    all_styles = {}
    dataset_info = {}
    metadata = {}

    if dataset_loaders is None:
        dataset_loaders = datasets

    t = time.time()
    for load_fn in dataset_loaders:
        with load_dataset(load_fn) as (data, queries, alpha, beta, name):
            signature = (name, alpha, beta)
            n, d = data.shape
            delta = 1/n
            styles = {}
            all_styles[signature] = styles
            
            sims_all = np.stack([data @ q for q in queries])
            eligible   = int((sims_all >= alpha).any(axis=0).sum())
            ineligible = int((sims_all <  beta ).all(axis=0).sum())

            true_close = eligible / n
            true_far = ineligible / n

            dist = 2
            target_close = eligible * tpr
            dataset_info[signature] = (
                n, d, alpha, beta, dist, queries, true_close, true_far, target_close
            )
            metadata[signature] = defaultdict(lambda: defaultdict(list))
            

            print(f"\n{'='*80}")
            print(f"Dataset: {name}, n={n}, d={d}, alpha={alpha:.3f}, beta={beta:.3f}, P={tpr:.2f}")
            print(f"True close count ≈ {eligible}, True beta-range count ≈ {n-ineligible}")
            print(f"Target close (TPR={tpr}) ≈ {target_close:.0f}")
            print(f"{'='*80}")

            lt1_configs = make_config(n)
            # Do LT1
            for config in lt1_configs:
                m, tau, linestyle = config
                mechanism_name = f'LT1_m{m}_tau{tau}'
                lt1_total, lt1_fnr, lt1_fpr = [], [], []

                info = metadata[signature][mechanism_name]
                info |= dict(m=m, tau=tau)

                run_fnr, run_fpr = [], []
                # Only computing random vectors once is fine here,
                # since exponential mechanism introduces noise.
                randvecs = random_gaussian_vectors(d, m * tau).reshape(tau, m, d)
                # Skip precomputation for m >= n, since it is very slow
                data_ips = compute_innerproducts(randvecs, data) if m < n else None

                for run in range(num_runs):
                    ds_factory = lambda eps: (
                        M_IP(data, randvecs, eps, delta, precomputed_innerproducts=data_ips)
                    )
                    eta_function = lambda ds: ds.compute_eta(alpha, tpr ** (1/tau))
                    fnr, fpr = sweep(
                        ds_factory, eps_vals, eta_function, queries, sims_all, alpha, beta,
                        label=f"{mechanism_name} (run {run+1}/{num_runs}):",
                    )
                    run_fnr.append(fnr)
                    run_fpr.append(fpr)
                del randvecs, data_ips
                gc.collect()

                lt1_fnr = np.mean(run_fnr, axis=0)
                lt1_fpr = np.mean(run_fpr, axis=0)

                all_results[signature][mechanism_name] = (lt1_fnr, lt1_fpr)
                if mechanism_name not in styles:
                    styles[mechanism_name] = {'color': f"C{len(styles)}", 'linestyle': linestyle}

            # Gaussian mechanism
            mechanism_name = 'Gaussian'
            gaussian_fnr = []
            gaussian_fpr = []
            info = metadata[signature][mechanism_name]

            for run in range(num_runs):
                ds_factory = lambda eps: (Gaussian(data, eps, delta))
                eta_function = lambda ds: norm.isf(tpr, loc=alpha, scale=ds.sigma)
                fnr, fpr = sweep(
                    ds_factory, eps_vals, eta_function, queries, sims_all, alpha, beta,
                    label=f"run {run+1}/{num_runs} {mechanism_name}",
                )
                run_fnr.append(fnr)
                run_fpr.append(fpr)
            
            gaussian_fnr = np.mean(run_fnr, axis=0)
            gaussian_fpr = np.mean(run_fpr, axis=0)

            all_results[signature][mechanism_name] = (gaussian_fnr, gaussian_fpr)
            if mechanism_name not in styles:
                styles[mechanism_name] = {'color': f"C{len(styles)}", 'linestyle': '-.'}

    print(f"Time elapsed: {time.time()-t}")

    return all_results, all_styles, dataset_info, metadata


def save_results(
        all_results, all_styles, dataset_info, metadata, eps_vals=DEFAULT_EPS_VALS, tpr=DEFAULT_TPR
    ):
    json_output_folder = os.path.join(HERE, 'output')
    os.makedirs(json_output_folder, exist_ok=True)
    json_output_path = os.path.join(json_output_folder, f'results_{str(tpr).split(".")[-1]}.json')

    export_data = {
        'eps_values': [float(x) for x in eps_vals],
        'P': float(tpr),
        'datasets': {}
    }

    for signature, mechanisms in all_results.items():
        name, alpha, beta = signature
        n, d, _, __, dist, queries, true_close, true_far, target_close = dataset_info[signature]
        dataset_key = f"{name}|alpha={alpha:.6g}|beta={beta:.6g}"

        export_data['datasets'][dataset_key] = {
            'dataset': name,
            'alpha': float(alpha),
            'beta': float(beta),
            'n': int(n),
            'd': int(d),
            'mechanisms': {}
        }

        for mechanism_name, (fnr, fpr) in mechanisms.items():
            info = metadata[signature][mechanism_name]
            export_data['datasets'][dataset_key]['mechanisms'][mechanism_name] = {
                'm': info.get('m', None),
                'tau': info.get('tau', None),
                'fnr': [float(x) for x in fnr],
                'fpr': [float(x) for x in fpr],
                'style': all_styles[signature][mechanism_name]
            }

    with open(json_output_path, 'w') as jsonfile:
        json.dump(export_data, jsonfile, indent=2)

    print(f"Results exported to: {json_output_path}")
    return json_output_path

def run_and_save_experiment(
        num_runs=DEFAULT_NUM_RUMS,
        tpr=DEFAULT_TPR,
        eps_vals=DEFAULT_EPS_VALS,
        dataset_loaders=datasets
    ):
    all_results, all_styles, dataset_params, metadata = run_experiment(
        num_runs, tpr, eps_vals, dataset_loaders,
    )
    json_path = save_results(
        all_results, all_styles, dataset_params, metadata, eps_vals, tpr,
    )
    return json_path

def main():
    run_and_save_experiment(
        num_runs=DEFAULT_NUM_RUMS,
        tpr=DEFAULT_TPR,
        eps_vals=DEFAULT_EPS_VALS,
        dataset_loaders=datasets,
    )

if __name__ == "__main__":
    main()
