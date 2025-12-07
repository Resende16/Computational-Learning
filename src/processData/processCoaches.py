import pandas as pd
import numpy as np

def getCoachAwards(coaches, csv_award):
    csv_award['num_prizes'] = 1

    awards_per_year = (
        csv_award.groupby(['playerID', 'year'])['num_prizes']
        .sum()
        .reset_index()
    )

    coaches = coaches.merge(
        awards_per_year,
        left_on=['coachID', 'year'],
        right_on=['playerID', 'year'],
        how='left'
    )

    coaches['num_prizes'] = coaches['num_prizes'].fillna(0)

    coaches.sort_values(by=["coachID", "year"], inplace=True)

    coaches['num_prizes'] = (
        coaches.groupby('coachID')['num_prizes']
        .cumsum()   
        .shift(1)   
        .fillna(0)  
    )

    coaches = coaches.drop(columns=['playerID'], errors='ignore')

    return coaches


def add_coach_tenure_years(coaches: pd.DataFrame) -> pd.DataFrame:
   
    df = coaches.sort_values(['coachID', 'tmID', 'year']).copy()

    df['tenure_group'] = (
        (df['tmID'] != df.groupby('coachID')['tmID'].shift(1)) |
        (df['year'] != df.groupby(['coachID', 'tmID'])['year'].shift(1) + 1)
    ).cumsum()

    df['coach_tenure_years'] = (
        df.groupby(['coachID', 'tmID', 'tenure_group']).cumcount()
    )

    df['coach_tenure_years'] = df['coach_tenure_years'].astype(int)

    df = df.drop(columns=['tenure_group'])
    return df


def add_coach_total_experience_prev(coachesDf):
    """
    Adiciona ao coachesDf:
      - coach_total_games_prev: nº total de jogos (won+lost) na carreira até AO ANO ANTERIOR
      - coach_total_playoff_games_prev: nº total de jogos de playoff (post_wins+post_losses)
        na carreira até AO ANO ANTERIOR.

    Conta apenas UM registo por (coachID, year): o stint menor (primeira equipa desse ano),
    para não sobrevalorizar treinadores com muitas mudanças de equipa no mesmo ano.
    """

    df = coachesDf.sort_values(['coachID', 'year', 'stint']).copy()

    per_year = (
        df
        .drop_duplicates(subset=['coachID', 'year'], keep='first')
        [['coachID', 'year', 'won', 'lost', 'post_wins', 'post_losses']]
        .copy()
    )

    stats_cols = ['won', 'lost', 'post_wins', 'post_losses']
    per_year[stats_cols] = per_year[stats_cols].apply(pd.to_numeric, errors='coerce').fillna(0)

    per_year = per_year.sort_values(['coachID', 'year'])

    per_year['reg_games'] = per_year['won'] + per_year['lost']
    per_year['po_games']  = per_year['post_wins'] + per_year['post_losses']

    per_year['coach_total_games_prev'] = (
        per_year
        .groupby('coachID')['reg_games']
        .cumsum()
        .shift(1)
    )

    per_year['coach_total_playoff_games_prev'] = (
        per_year
        .groupby('coachID')['po_games']
        .cumsum()
        .shift(1)
    )

    per_year[['coach_total_games_prev', 'coach_total_playoff_games_prev']] = (
        per_year[['coach_total_games_prev', 'coach_total_playoff_games_prev']].fillna(0)
    )

    # 5) juntar de volta a coachesDf completo (com todos os stints)
    coachesDf = coachesDf.merge(
        per_year[['coachID', 'year', 'coach_total_games_prev', 'coach_total_playoff_games_prev']],
        on=['coachID', 'year'],
        how='left'
    )

    return coachesDf


def get_past_coach_stats(coaches):
    coaches = coaches.sort_values(by=["coachID", "year", "stint"]).copy()
    stats_cols = ['won', 'lost', 'post_wins', 'post_losses']
    history_stats = []

    for year in sorted(coaches['year'].unique()):
        current_coaches = coaches.loc[coaches['year'] == year, 'coachID'].unique()

        coach_history = coaches.query("coachID in @current_coaches and year < @year")

        if coach_history.empty:
            continue

        last_years = coach_history.groupby('coachID')['year'].max().reset_index()

        last_stats = coach_history.merge(last_years, on=['coachID', 'year'], how='inner')

        last_stats[stats_cols] = last_stats[stats_cols].apply(pd.to_numeric, errors='coerce')

        summary = last_stats.groupby('coachID', as_index=False)[stats_cols].sum()
        summary['year'] = year

        history_stats.append(summary)

    if not history_stats:
        return coaches

    history_stats = pd.concat(history_stats, ignore_index=True)

    #  histórico ao dataframe original
    coaches = coaches.merge(history_stats, on=['coachID', 'year'], how='left',
                            suffixes=('', '_prev'))

    rename_map = {
        'won_prev': 'coach_won_prev_year',
        'lost_prev': 'coach_lost_prev_year',
        'post_wins_prev': 'coach_post_wins_prev_year',
        'post_losses_prev': 'coach_post_losses_prev_year'
    }
    coaches.rename(columns=rename_map, inplace=True)

    return coaches

def cleanCoach(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=['lgID'], axis=1, errors="ignore")
    return df




def add_coach_playoff_progress_prev(coachesDf, teamsDf):
  

    coaches_ext = coachesDf.merge(
        teamsDf[['tmID', 'year', 'playoff_progress']],
        on=['tmID', 'year'],
        how='left'
    )

    # 2) para cada coachID/year, ficar com o stint máximo (última equipa nesse ano)
    coaches_last = (
        coaches_ext
        .sort_values(['coachID', 'year', 'stint'])
        .drop_duplicates(subset=['coachID', 'year'], keep='last')
        [['coachID', 'year', 'playoff_progress']]
    )

    rows = []
    for year in sorted(coaches_last['year'].unique()):
        prev_year = year - 1
        prev_stats = coaches_last[coaches_last['year'] == prev_year][
            ['coachID', 'playoff_progress']
        ].copy()

        if prev_stats.empty:
            continue

        prev_stats.rename(
            columns={'playoff_progress': 'coach_playoff_progress_prev_year'},
            inplace=True
        )
        prev_stats['year'] = year
        rows.append(prev_stats)

    if not rows:
        coachesDf['coach_playoff_progress_prev_year'] = 0
        return coachesDf

    history = pd.concat(rows, ignore_index=True)

    coachesDf = coachesDf.merge(
        history,
        on=['coachID', 'year'],
        how='left'
    )

    coachesDf['coach_playoff_progress_prev_year'] = (
        coachesDf['coach_playoff_progress_prev_year'].fillna(0)
    )

    return coachesDf




def setUpCoach(pd_coach,pd_award):
    pd_coach = cleanCoach(pd_coach)
    pd_coach=getCoachAwards(pd_coach,pd_award)
    pd_coach=get_past_coach_stats(pd_coach)
    pd_coach.to_csv("processDataSet/output_coaches.csv", index=False)

csv_coach = pd.read_csv("./dataset/coaches.csv")
csv_awards = pd.read_csv("./dataset/awards_players.csv")


setUpCoach(csv_coach,csv_awards)



## TODO ADICIONAR TODAS AS ALTERAÇOES A COUCH
## TODO ADICIONAR NUMERO TOTAL DE PREMIO PARA cada equipa
## TODO add to the table teams the number of prizes the coach has
#TODO number of victories and defeats of coach in previous year