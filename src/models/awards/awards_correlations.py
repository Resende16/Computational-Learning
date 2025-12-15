from src.models.awards.awards_model import AwardsPersonalizedModel
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")


def _label_award_for_df(awards_df: pd.DataFrame, award: str, df_year: pd.DataFrame) -> pd.Series:
   
    year = df_year["year"].iloc[0]
    winners = awards_df[
        (awards_df["award"] == award) &
        (awards_df["year"] == year)
    ]["playerID"].unique()
    return df_year["playerID"].isin(winners).astype(int)


def _label_coach_award(awards_df: pd.DataFrame, df_year: pd.DataFrame) -> pd.Series:
 
    year = df_year["year"].iloc[0]
    winners = awards_df[
        (awards_df["award"] == "Coach of the Year") &
        (awards_df["year"] == year)
    ]["playerID"].unique()
    return df_year["coachID"].isin(winners).astype(int)

def compute_and_plot_correlations(
    max_year: int = 11,
    output_dir: str = "correlation_matrices"
):
   
    os.makedirs(output_dir, exist_ok=True)

    from parser import get_historical_data

    hist = get_historical_data(max_year)
    model = AwardsPersonalizedModel(historical_data=hist)
    model.load_and_engineer()

    df_players = model.df.copy()
    df_coaches = getattr(model, "df_coaches", None)
    awards_df = model.awards.copy()

    for award, feat_list in model.FEATURE_MAP.items():
        print(f"\n[Correlations] {award}")

        if award == "Coach of the Year":
            if df_coaches is None or df_coaches.empty:
                print("  -> df_coaches is empty, skipping.")
                continue

            df_award_all = df_coaches.copy()

            labeled_frames = []
            for year, df_year in df_award_all.groupby("year"):
                if df_year.empty:
                    continue
                df_temp = df_year.copy()
                df_temp["is_winner"] = _label_coach_award(awards_df, df_temp)
                labeled_frames.append(df_temp)

            if not labeled_frames:
                print("  -> No data with winners, skipping.")
                continue

            df_award_all = pd.concat(labeled_frames, ignore_index=True)

            avail_feats = [f for f in feat_list if f in df_award_all.columns]
            if not avail_feats:
                print("  -> No available features in this df, skipping.")
                continue

            cols_for_corr = avail_feats + ["is_winner"]
            corr_df = df_award_all[cols_for_corr].corr(method="pearson")

        else:
            df_award_all = df_players.copy()

            df_award_all = model._apply_award_specific_filters(
                award, df_award_all)

            if df_award_all.empty:
                print("  -> No data after filters, skipping.")
                continue

            labeled_frames = []
            for year, df_year in df_award_all.groupby("year"):
                if df_year.empty:
                    continue
                df_temp = df_year.copy()
                df_temp["is_winner"] = _label_award_for_df(
                    awards_df, award, df_temp)
                labeled_frames.append(df_temp)

            if not labeled_frames:
                print("  -> No data with winners, skipping.")
                continue

            df_award_all = pd.concat(labeled_frames, ignore_index=True)

            if df_award_all["is_winner"].sum() == 0:
                print("  -> No winners marked in this df, skipping.")
                continue

            avail_feats = [f for f in feat_list if f in df_award_all.columns]
            if not avail_feats:
                print("  -> No available features in this df, skipping.")
                continue

            cols_for_corr = avail_feats + ["is_winner"]
            corr_df = df_award_all[cols_for_corr].corr(method="pearson")

        fig, ax = plt.subplots(
            figsize=(1.2 * len(cols_for_corr), 1.0 * len(cols_for_corr)))
        cax = ax.matshow(corr_df, cmap="coolwarm", vmin=-1, vmax=1)
        fig.colorbar(cax)

        ax.set_xticks(range(len(cols_for_corr)))
        ax.set_yticks(range(len(cols_for_corr)))
        ax.set_xticklabels(cols_for_corr, rotation=90)
        ax.set_yticklabels(cols_for_corr)

        ax.set_title(f"Correlation — {award}", pad=20)

        plt.tight_layout()

        safe_name = award.replace(" ", "_").replace("/", "_")
        fname = os.path.join(output_dir, f"corr_matrix_{safe_name}.png")
        plt.savefig(fname, dpi=150)
        plt.close()

        print(f"  -> Heatmap saved at: {fname}")

def run_correlations():
  
    compute_and_plot_correlations(
        max_year=11, output_dir="correlation_matrices")


if __name__ == "__main__":
    run_correlations()
