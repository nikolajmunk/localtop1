import os

from dataset_handling import HERE
from experiment import run_and_save_experiment
from plotting import load_results_json, plot_results

def main():
    run_plotting = True
    show_plots = False

    json_path = run_and_save_experiment()

    print(f"Driver finished. Results JSON: {json_path}")

    if run_plotting:
        plots_dir = os.path.join(HERE, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        plot_inputs = load_results_json(json_path)
        plot_results(*plot_inputs, out_dir=plots_dir, show=show_plots)


if __name__ == "__main__":
    main()
