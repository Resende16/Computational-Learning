

import pandas as pd

pd.set_option('future.no_silent_downcasting', True)


from models.rankModels.rankModels import  mainRank, notPlotsMain



if __name__ == "__main__":
   mainRank()
   #notPlotsMain(9,10,features=["ToThepastI","feature_engineering","playestatsteam5","numprizeteam","coachStats","sameCoach","playoffStreak"])