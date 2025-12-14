import pandas as pd
import numpy as np


def cleanAwards(awards: pd.DataFrame) -> pd.DataFrame:
    awards = awards.drop(columns=['lgID'], axis=1)
    awards['award'] = awards['award'].replace(
        "Kim Perrot Sportsmanship", "Kim Perrot Sportsmanship Award")

    return awards


def setUpAward(awards):
    awards = cleanAwards(awards)
    awards.to_csv('./processDataSet/output_awards.csv', index=False)


AWARD_WEIGHTS = {
    'Most Valuable Player': 5,
    'WNBA Finals Most Valuable Player': 4,
    'Defensive Player of the Year': 4,
    'Rookie of the Year': 3,
    'Most Improved Player': 3,
    'Sixth Woman of the Year': 3,
    'All-Star Game Most Valuable Player': 2,
    'Kim Perrot Sportsmanship': 2,
    'WNBA All-Decade Team': 1,
    'WNBA All Decade Team Honorable Mention': 1,
}


def build_prev_award_score(awards_df):
    awards_df = awards_df.copy()
    awards_df['award_weight'] = awards_df['award'].map(AWARD_WEIGHTS).fillna(0)

    per_year = (awards_df
                .groupby(['playerID', 'year'])['award_weight']
                .sum()
                .reset_index(name='award_score_year'))

    per_year['year'] = per_year['year'] + 1
    per_year = per_year.rename(
        columns={'award_score_year': 'award_score_prev'})
    return per_year


if __name__ == "__main__":
    pd.read_csv("./dataset/awards_players.csv")
