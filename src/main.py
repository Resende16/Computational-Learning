import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from awards import runYear11A
from models.rankModels.run import  mainRank, runYear11R
from models.coaches.coaches import main2

pd.set_option('future.no_silent_downcasting', True)

def runYear11():
   runYear11R()
   #main2()
   #runYear11A()



if __name__ == "__main__":
   #final2()
   #
   #runYear11R()

   mainRank(True)
    # matrix_all()
    # notPlotsMain(9,10,features=["ToThepastI","feature_engineering","playestatsteam5","numprizeteam","coachStats","sameCoach","playoffStreak"])
