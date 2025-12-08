import pandas as pd
from awards import runYear11A
from models.rankModels.run import  mainRank, notPlotsMain
from models.coaches.coaches import main2
from processData.processDataPlayer_team import build_prev_player_features_df, engineer_player_features, get_top_players_by_year, merge_awards_into_player_feats
from processData.processDataTeams import add_top_player_counts_to_teams
pd.set_option('future.no_silent_downcasting', True)
import matplotlib.pyplot as plt
import seaborn as sns

import pandas as pd


def runYear11():
   #runYear11R()
   main2()
   runYear11A()




if __name__ == "__main__":
   #runYear11()
   mainRank(False)
   #matrix_all()
   #notPlotsMain(9,10,features=["ToThepastI","feature_engineering","playestatsteam5","numprizeteam","coachStats","sameCoach","playoffStreak"])


