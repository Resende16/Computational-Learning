from dataclasses import dataclass
import pandas as pd

@dataclass
class HistoricalData:
    awards: pd.DataFrame
    coaches: pd.DataFrame
    players_teams: pd.DataFrame
    teams: pd.DataFrame
    series_post: pd.DataFrame
    teams_post: pd.DataFrame
    players: pd.DataFrame

@dataclass
class PreseasonData:
    coaches: pd.DataFrame
    player_teams: pd.DataFrame
    teams: pd.DataFrame