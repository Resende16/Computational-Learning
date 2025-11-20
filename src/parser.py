import pandas as pd
# chat goat 

def parse_awards_players(path="dataset/awards_players.csv"):
    df = pd.read_csv(path)
    return df["award"].unique()

def parse_coaches(path="dataset/coaches.csv"):
    df = pd.read_csv(path)
    return df[["won", "lost"]].describe()

def parse_players_teams(path="dataset/players_teams.csv"):
    df = pd.read_csv(path)
    return df[["points", "assists", "rebounds"]].describe()

def parse_players(path="dataset/players.csv"):
    df = pd.read_csv(path)
    return len(df)

def parse_series_post(path="dataset/series_post.csv"):
    df = pd.read_csv(path)
    return df["series"].unique()

def parse_teams_post(path="dataset/teams_post.csv"):
    df = pd.read_csv(path)
    return df[["W", "L"]].describe()

def parse_teams(path="dataset/teams.csv"):
    df = pd.read_csv(path)
    return df[["won", "lost", "GP"]].describe()



def generate_preseason_data(coaches_df, players_df, teams_df, year):
    
    
    coaches_year = coaches_df[coaches_df['year'] == year].copy()
    coaches_preseason = coaches_year[['coachID', 'year', 'tmID', 'lgID']].copy()
    coaches_preseason['stint'] = 0


    players_year = players_df[players_df['year'] == year].copy()
    players_preseason = players_year[['playerID', 'year', 'tmID', 'lgID']].copy()
    players_preseason['stint'] = 0

  
    teams_preseason = teams_df[teams_df['year'] == year].copy()

    return coaches_preseason, players_preseason, teams_preseason



def load_historical_data(year,
                         path_series_post="dataset/series_post.csv",
                         path_players_teams="dataset/players_teams.csv",
                         path_coaches="dataset/coaches.csv",
                         path_awards_players="dataset/awards_players.csv",
                         path_teams_post="dataset/teams_post.csv"):

    df_series_post = pd.read_csv(path_series_post)
    df_players_teams = pd.read_csv(path_players_teams)
    df_coaches = pd.read_csv(path_coaches)
    df_awards_players = pd.read_csv(path_awards_players)
    df_teams_post = pd.read_csv(path_teams_post)

    df_series_post_hist = df_series_post[df_series_post['year'] < year].copy()
    df_players_teams_hist = df_players_teams[df_players_teams['year'] < year].copy()
    df_coaches_hist = df_coaches[df_coaches['year'] < year].copy()
    df_awards_players_hist = df_awards_players[df_awards_players['year'] < year].copy()
    df_teams_post_hist = df_teams_post[df_teams_post['year'] < year].copy()

    return (df_series_post_hist,
            df_players_teams_hist,
            df_coaches_hist,
            df_awards_players_hist,
            df_teams_post_hist)





def get_winners_by_conference(df_teams, year):
    
    df_year = df_teams[df_teams['year'] == year].copy()
    
    df_year = df_year.sort_values(by=['confID', 'rank'])
    
    winners_by_conf = {}
    for conf in df_year['confID'].unique():
        winners_by_conf[conf] = df_year[df_year['confID'] == conf]['tmID'].tolist()
    
    return winners_by_conf


if __name__ == "__main__":
    print("\nAwards únicos:", parse_awards_players())
    print("\nResumo coaches:", parse_coaches())
    print("\nResumo players_teams:", parse_players_teams())
    print("\nNúmero total de jogadores:", parse_players())
    print("\nSéries de playoffs:", parse_series_post())
    print("\nResumo teams_post:", parse_teams_post())
    print("\nResumo teams:", parse_teams())


