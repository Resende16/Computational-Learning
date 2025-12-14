import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from models.rankModels.run import  mainRank, runYear11R
from models.coaches.coaches import main2
from awards_model import runYear11A

pd.set_option('future.no_silent_downcasting', True)

def runYear11():
   runYear11R()
   main2()
   runYear11A()



if __name__ == "__main__":
   
   runYear11()
   