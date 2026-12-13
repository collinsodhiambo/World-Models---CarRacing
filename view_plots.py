import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.visualization import (
    plot_optimization_history,
    plot_intermediate_values,
    plot_parallel_coordinate,
    plot_param_importances,
)

study_name = "ppo_car_racing_sweep"
storage_name = JournalStorage(JournalFileBackend(f"{study_name}.log"))
study = optuna.load_study(study_name=study_name, storage=storage_name)

best_trial = study.best_trial
print(f"Number of trials found: {len(study.trials)}")
print(
    f"\n================================Best trial is trial {best_trial.number} with value {best_trial.values[0]} | ======================================\n"
)
for k, v in best_trial.params.items():
    if isinstance(v, float):
        v = round(v, 8)
    print(f"\t\t\t\t|\t{k} = {v}\t\t\t|\t\t\t\t\t\t\t")

print("Generating HTML plots...")

# Save Optimization History
try:
    fig1 = plot_optimization_history(study)
except Exception as e:
    print(f"[WARNING]! Got error {e}! Exitting...")
    import sys

    sys.exit(1)

fig1.write_html("plot_history.html")

# Save the Pruning Funnel
fig2 = plot_intermediate_values(study)
fig2.write_html("plot_pruning.html")


# Save Parameter Importances
try:
    fig3 = plot_param_importances(study)
except Exception as e:
    print(f"[WARNING!] Got error {e}! Exitting...")
    import sys

    sys.exit(1)

fig3.write_html("plot_importance.html")

# Save Parallel Coordinates (focusing on a few key params)
fig4 = plot_parallel_coordinate(
    study,
    params=[k for k, _ in best_trial.params.items()],
)
fig4.write_html("plot_parallel.html")

print("Done! Open the .html files in your web browser.")
