import pandas as pd
from awards import runYear11A
from models.rankModels.run import  runYear11R

pd.set_option('future.no_silent_downcasting', True)





def runYear11():
   #runYear11R()
   #runYear11C()
   runYear11A()



if __name__ == "__main__":
   runYear11()
   #mainRank()
   #notPlotsMain(9,10,features=["ToThepastI","feature_engineering","playestatsteam5","numprizeteam","coachStats","sameCoach","playoffStreak"])