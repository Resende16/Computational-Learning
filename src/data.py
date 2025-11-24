from dataclasses import dataclass
import pandas as pd

@dataclass
class SeasonData:
    """
    Container for WNBA season data. May represent
    pre-season or post-season data for a given year, as well
    as historical data spanning multiple years, for training.
    """
    awards: pd.DataFrame
    coaches: pd.DataFrame
    players_teams: pd.DataFrame
    teams: pd.DataFrame
    series_post: pd.DataFrame
    teams_post: pd.DataFrame
    players: pd.DataFrame

@dataclass
class ModelResults:
    """
    Container for model evaluation results for a given year.
    """
    year: int
    predictions: pd.DataFrame
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
