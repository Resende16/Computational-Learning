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


if __name__ == "__main__":
    print("\nAwards únicos:", parse_awards_players())
    print("\nResumo coaches:", parse_coaches())
    print("\nResumo players_teams:", parse_players_teams())
    print("\nNúmero total de jogadores:", parse_players())
    print("\nSéries de playoffs:", parse_series_post())
    print("\nResumo teams_post:", parse_teams_post())
    print("\nResumo teams:", parse_teams())


