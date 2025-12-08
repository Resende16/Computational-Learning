import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_mae_over_years(all_mae_results,
                        title_prefix="MAE (rank)",
                        out_path="results/resultsRanksMae.png"):

    plt.figure(figsize=(10, 6))

    linestyles = ['-', '--', ':']
    markers = ['o', 's', '^']

    for i, ((model_type, feature_name), year_dict) in enumerate(all_mae_results.items()):
        years = sorted(year_dict.keys())
        maes = [year_dict[y] for y in years]

        label = f"{model_type} | {i}"
        ls = linestyles[i % len(linestyles)]
        mk = markers[i % len(markers)]

        plt.plot(years, maes, linestyle=ls, marker=mk, label=label)

    plt.xlabel("Year")
    plt.ylabel("MAE (|rank_real - rank_previsto|)")
    plt.title(f"{title_prefix} by year")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Gráfico MAE guardado em: {out_path}")


def plot_accuracies_over_years(all_results,
                               title_prefix="Accuracy",
                               out_path="results/resultsRanks.png"):

    plt.figure(figsize=(10, 6))

    linestyles = ['-', '--', ':']
    markers = ['o', 's', '^']

    for i, ((model_type, feature_name), year_dict) in enumerate(all_results.items()):
        years = sorted(year_dict.keys())
        accs = [year_dict[y] for y in years]

        label = f"{model_type} | {i}"
        ls = linestyles[i % len(linestyles)]
        mk = markers[i % len(markers)]

        plt.plot(years, accs, linestyle=ls, marker=mk, label=label)

    plt.xlabel("Year")
    plt.ylabel("Exact accuracy")
    plt.title(f"{title_prefix} by year")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Gráfico guardado em: {out_path}")


def save_rank_correlation(df_train, year, prefix="",target='rank'):
    

    num_cols = df_train.select_dtypes(include=['int64', 'float64']).columns

    if target not in num_cols:
        num_cols = list(num_cols) + [target]

    corr = df_train[num_cols].corr()

    corr_rank = corr[[target]].sort_values(target, ascending=False)

    csv_path = f"results/corr/{prefix}corr_rank_year_{year}.csv"
    corr_rank.to_csv(csv_path)

    plt.figure(figsize=(6, max(4, len(corr_rank) * 0.25)))
    sns.heatmap(corr_rank, annot=False, cmap="coolwarm", center=0)
    plt.title(f"Correlation with {target} (train < year {year})")
    plt.tight_layout()
    png_path = f"results/corr/{prefix}corr_rank_year_{year}.png"
    plt.savefig(png_path)
    plt.close()



def plot_rankcorr_over_years(all_rankcorr_results,
                             title_prefix="Rank correlation",
                             out_path="results/resultsRanksCorr.png"):

    plt.figure(figsize=(10, 6))

    linestyles = ['-', '--', ':']
    markers = ['o', 's', '^']

    for i, ((model_type, feature_name), year_dict) in enumerate(all_rankcorr_results.items()):
        years = sorted(year_dict.keys())
        corrs = [year_dict[y] for y in years]

        label = f"{model_type} | {i}"  # ou usa feature_name se quiseres
        ls = linestyles[i % len(linestyles)]
        mk = markers[i % len(markers)]

        plt.plot(years, corrs, linestyle=ls, marker=mk, label=label)

    plt.xlabel("Year")
    plt.ylabel("Spearman rank correlation")
    plt.title(f"{title_prefix} by year")
    plt.ylim(-1.0, 1.0)  # Spearman vai de -1 a 1
    plt.legend(ncol=2, fontsize="small")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Gráfico rank correlation guardado em: {out_path}")


def summarize_rankcorr(all_rankcorr_results, last_n_years=None):
    """
    all_rankcorr_results: dict[(model_type, feature_name) -> {year: corr}]
    last_n_years: se None, só devolve média global; se int, também devolve média nos últimos N anos
    """
    summary = {}

    for (model_type, feature_name), year_dict in all_rankcorr_results.items():
        years = sorted(year_dict.keys())
        corrs = [year_dict[y] for y in years]

        overall_mean = float(np.mean(corrs)) if corrs else np.nan

        if last_n_years is not None and len(years) > 0:
            years_last = years[-last_n_years:]
            corrs_last = [year_dict[y] for y in years_last]
            last_mean = float(np.mean(corrs_last)) if corrs_last else np.nan
        else:
            last_mean = None

        summary[(model_type, feature_name)] = {
            "overall_mean_corr": overall_mean,
            f"last_{last_n_years}_years_mean_corr": last_mean,
        }

    return summary


def summarize_rankcorr_specific_years(all_rankcorr_results, years_subset):
    years_subset = set(years_subset)
    summary = {}

    for key, year_dict in all_rankcorr_results.items():
        corrs = [corr for y, corr in year_dict.items() if y in years_subset]
        mean_corr = float(np.mean(corrs)) if corrs else np.nan
        summary[key] = {"subset_mean_corr": mean_corr}

    return summary



def summarize_mae_specific_years(all_mae_results, years_subset):
    years_subset = set(years_subset)
    summary = {}

    for key, year_dict in all_mae_results.items():
        maes = [mae for y, mae in year_dict.items() if y in years_subset]
        mean_mae = float(np.mean(maes)) if maes else np.nan
        summary[key] = {"subset_mean_mae": mean_mae}

    return summary
