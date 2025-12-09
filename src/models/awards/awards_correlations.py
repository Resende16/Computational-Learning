# awards_correlations.py

import warnings
warnings.filterwarnings("ignore")

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.models.awards.awards_model import AwardsPersonalizedModel  # importa a tua classe


def _label_award_for_df(awards_df: pd.DataFrame, award: str, df_year: pd.DataFrame) -> pd.Series:
    """
    Cria label binária is_winner para um certo prémio e uma época (df_year tem uma só year).
    """
    year = df_year["year"].iloc[0]
    winners = awards_df[
        (awards_df["award"] == award) &
        (awards_df["year"] == year)
    ]["playerID"].unique()
    return df_year["playerID"].isin(winners).astype(int)


def _label_coach_award(awards_df: pd.DataFrame, df_year: pd.DataFrame) -> pd.Series:
    """
    Label binária para Coach of the Year (usa coachID na tabela de coaches). 
    No teu modelo original o prémio vem em 'playerID' mas mapeia para coachID. [file:1]
    """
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
    """
    Gera matrizes de correlação (heatmaps) para cada prémio, usando as features
    definidas em AwardsPersonalizedModel.FEATURE_MAP e os dados já engenheirados. [file:1]
    Cada prémio terá um ficheiro PNG no diretório output_dir.
    """
    # garantir diretório de saída
    os.makedirs(output_dir, exist_ok=True)

    # carregar dados históricos e fazer feature engineering tal como no modelo principal
    from parser import get_historical_data  # mesma função que usas em awards_model.py [file:1]

    hist = get_historical_data(max_year)
    model = AwardsPersonalizedModel(historical_data=hist)
    model.load_and_engineer()  # preenche model.df, model.df_coaches, model.awards, model.teams_df [file:1]

    df_players = model.df.copy()
    df_coaches = getattr(model, "df_coaches", None)
    awards_df = model.awards.copy()

    # para cada prémio definido no FEATURE_MAP
    for award, feat_list in model.FEATURE_MAP.items():
        print(f"\n[Correlações] {award}")

        # tratar caso especial Coach of the Year (usa df_coaches)
        if award == "Coach of the Year":
            if df_coaches is None or df_coaches.empty:
                print("  -> df_coaches vazio, a saltar.")
                continue

            # juntar todos os anos com pelo menos um registo
            df_award_all = df_coaches.copy()

            # construir label is_winner ano a ano
            labeled_frames = []
            for year, df_year in df_award_all.groupby("year"):
                if df_year.empty:
                    continue
                df_temp = df_year.copy()
                df_temp["is_winner"] = _label_coach_award(awards_df, df_temp)
                labeled_frames.append(df_temp)

            if not labeled_frames:
                print("  -> Sem dados com winners, a saltar.")
                continue

            df_award_all = pd.concat(labeled_frames, ignore_index=True)

            # features disponíveis
            avail_feats = [f for f in feat_list if f in df_award_all.columns]
            if not avail_feats:
                print("  -> Nenhuma feature disponível neste df, a saltar.")
                continue

            cols_for_corr = avail_feats + ["is_winner"]
            corr_df = df_award_all[cols_for_corr].corr(method="pearson")

        else:
            # prémios de jogadoras: usar df_players e os mesmos filtros específicos que usas no treino [file:1]
            df_award_all = df_players.copy()

            # aplicar filtros específicos por prémio, reaproveitando o método privado
            df_award_all = model._apply_award_specific_filters(award, df_award_all)

            if df_award_all.empty:
                print("  -> Após filtros, sem dados. A saltar.")
                continue

            # construir label is_winner ano a ano
            labeled_frames = []
            for year, df_year in df_award_all.groupby("year"):
                if df_year.empty:
                    continue
                df_temp = df_year.copy()
                df_temp["is_winner"] = _label_award_for_df(awards_df, award, df_temp)
                labeled_frames.append(df_temp)

            if not labeled_frames:
                print("  -> Sem dados com winners, a saltar.")
                continue

            df_award_all = pd.concat(labeled_frames, ignore_index=True)

            # filtrar de novo para garantir que existe pelo menos um winner
            if df_award_all["is_winner"].sum() == 0:
                print("  -> Não há vencedores marcados neste df, a saltar.")
                continue

            # features disponíveis
            avail_feats = [f for f in feat_list if f in df_award_all.columns]
            if not avail_feats:
                print("  -> Nenhuma feature disponível neste df, a saltar.")
                continue

            cols_for_corr = avail_feats + ["is_winner"]
            corr_df = df_award_all[cols_for_corr].corr(method="pearson")

        # plot do heatmap simples com matplotlib
        fig, ax = plt.subplots(figsize=(1.2 * len(cols_for_corr), 1.0 * len(cols_for_corr)))
        cax = ax.matshow(corr_df, cmap="coolwarm", vmin=-1, vmax=1)
        fig.colorbar(cax)

        ax.set_xticks(range(len(cols_for_corr)))
        ax.set_yticks(range(len(cols_for_corr)))
        ax.set_xticklabels(cols_for_corr, rotation=90)
        ax.set_yticklabels(cols_for_corr)

        ax.set_title(f"Correlação — {award}", pad=20)

        plt.tight_layout()

        # nome do ficheiro
        safe_name = award.replace(" ", "_").replace("/", "_")
        fname = os.path.join(output_dir, f"corr_matrix_{safe_name}.png")
        plt.savefig(fname, dpi=150)
        plt.close()

        print(f"  -> Heatmap salvo em: {fname}")


def run_correlations():
    """
    Função de entrada simples para correres diretamente:
    python awards_correlations.py
    """
    compute_and_plot_correlations(max_year=11, output_dir="correlation_matrices")


if __name__ == "__main__":
    run_correlations()
