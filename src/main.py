import pandas as pd
from models.rankModels.run import   runYear11R
from models.coaches.coaches import main2
from models.awards.awards_model import predict_year11_on_test_candidates


pd.set_option('future.no_silent_downcasting', True)

def runYear11():
   runYear11R()
   main2()
   predict_year11_on_test_candidates()



if __name__ == "__main__":
   
   runYear11()
   