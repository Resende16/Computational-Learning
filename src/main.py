

import pandas as pd
pd.set_option('future.no_silent_downcasting', True)


from models.rankModels.rankModels import evaluate_accuracy_all_years_v2


    
if __name__ == "__main__":
   df_teams = pd.read_csv("dataset/teams.csv")
   features = ["feature_engineering", "playestatsteam", "numprizeteam"]
   overall_accuracy_by_year, accuracy_by_conf_by_year=evaluate_accuracy_all_years_v2(df_teams, start_year=10, end_year=10,features=features)  
   print("Overall accuracy by year:", overall_accuracy_by_year)
   print("Accuracy by conference by year:", accuracy_by_conf_by_year)