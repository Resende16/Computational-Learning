import pandas as pd
import numpy as np




def setUpAward(awards):
    awards['award'] = awards['award'].replace("Kim Perrot Sportsmanship", "Kim Perrot Sportsmanship Award")
    awards = awards.drop(columns=['lgID'], axis=1)
    awards.to_csv('./processDataSet/output_awards.csv', index=False)




if __name__ == "__main__":
    pd.read_csv("./dataset/awards_players.csv")

