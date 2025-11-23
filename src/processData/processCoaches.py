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


# CALCULA  QUANTAS DERROTAS E WIN O COACH TEM ANTES DO YEAR X
def get_past_coach_stats(coaches):

    coaches = coaches.sort_values(by=["coachID", "year", "stint"]).copy()
    stats_cols = ['won', 'lost', 'post_wins', 'post_losses']
    history_stats = []

    for year in sorted(coaches['year'].unique()):

        current_coaches = coaches.loc[coaches['year'] == year, 'coachID'].unique()

        # history of the coach before that year
        coach_history = coaches.query("coachID in @current_coaches and year < @year")

        # Último ano antes do atual para cada treinador
        last_years = coach_history.groupby('coachID')['year'].max().reset_index()

        # Estatísticas da última época
        last_stats = coaches.merge(last_years, on=['coachID', 'year'], how='right')

        # Garantir que os campos são numéricos
        last_stats[stats_cols] = last_stats[stats_cols].apply(pd.to_numeric, errors='coerce')

        # stat sums
        summary = last_stats.groupby('coachID', as_index=False)[stats_cols].sum()
        summary['year'] = year  

        history_stats.append(summary)

    history_stats = pd.concat(history_stats, ignore_index=True)

    coaches = coaches.merge(history_stats, on=['coachID', 'year'], how='right', suffixes=('', '_prev'))

    coaches = coaches.dropna(thresh=6).copy()
    # REMOVE EXTREME NULL VALUES

    rename_map = {
        'won': 'coach_won_prev_year',
        'lost': 'coach_lost_prev_year',
        'post_wins': 'coach_post_wins_prev_year',
        'post_losses': 'coach_post_losses_prev_year'
    }
    coaches.rename(columns=rename_map, inplace=True)
    return coaches
def cleanCoach(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=['lgID'], axis=1, errors="ignore")
    return df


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