import argparse
import pandas as pd

from data import SeasonData

#--------- --------- --------- 
# Summary of dataset statistics
#--------- --------- ---------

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


def export_preseason_tables(year,
                            path_coaches="dataset/coaches.csv",
                            path_players_teams="dataset/players_teams.csv",
                            path_teams="dataset/teams.csv",
                            export_folder="dataset/year11"):

    coaches_preseason = (
        pd.read_csv(path_coaches)
        .query('year == @year')
        .loc[:, ['coachID', 'year', 'tmID', 'lgID', 'stint']]
        .sort_values(by=['tmID', 'stint'])
        .drop_duplicates(subset=['tmID'], keep='first')
        .assign(stint=0)
    )
    coaches_preseason.to_csv("dataset/year11/coaches.csv", index=False)

    players_teams_preseason = (
        pd.read_csv(path_players_teams)
        .query('year == @year')
        .loc[:, ['playerID', 'year', 'tmID', 'lgID', 'stint']]
        .sort_values(by=['playerID', 'tmID', 'stint'])
        .drop_duplicates(subset=['playerID', 'tmID'], keep='first')
        .assign(stint=0)
    )
    players_teams_preseason.to_csv("dataset/year11/players_teams.csv", index=False)

    teams_preseason = (
        pd.read_csv(path_teams)
        .query('year == @year')
        .loc[:, ['year', 'lgID', 'tmID', 'franchID', 'confID', 'name', 'arena']]
    )
    teams_preseason.to_csv("dataset/year11/teams.csv", index=False)




def get_preseason_dataYear11(path_coaches="dataset/year11/coaches.csv",
                       path_players_teams="dataset/year11/players_teams.csv",
                        path_teams="dataset/year11/teams.csv",
                        path_players="dataset/players.csv"):
    
    coaches_preseason = pd.read_csv(path_coaches)
    players_teams_preseason = pd.read_csv(path_players_teams)
    teams_preseason = pd.read_csv(path_teams)
    players = pd.read_csv(path_players)
    return SeasonData(
        awards = pd.DataFrame(),
        coaches = coaches_preseason,
        players_teams = players_teams_preseason,
        teams = teams_preseason,
        series_post = pd.DataFrame(),
        teams_post = pd.DataFrame(),
        players = players
    )




#--------- --------- --------- ---------
# Get preseason data for a year, to be  
# used for testing + inference
#--------- --------- --------- ---------


def get_preseason_data(year,
                   path_coaches="dataset/coaches.csv",
                   path_players_teams="dataset/players_teams.csv",
                   path_teams="dataset/teams.csv",
                   path_players="dataset/players.csv"):
    

    if year == 11:
        return get_preseason_dataYear11(
            path_coaches=path_coaches,
            path_players_teams=path_players_teams,
            path_teams=path_teams,
            path_players=path_players
        )
    else:

        coaches_preseason = (pd.read_csv(path_coaches)
                    .query('year == @year')
                    .loc[:, ['coachID', 'year', 'tmID', 'lgID', 'stint']]
                # drop dupe coaches for a team, otherwise leaks solution
                # + stint=0 at season start
                    .sort_values(by=['tmID', 'stint'])
                    .drop_duplicates(subset=['tmID'], keep='first')
                    .assign(stint=0))

        players_teams_preseason = (pd.read_csv(path_players_teams)
                    .query('year == @year')
                    .loc[:, ['playerID', 'year', 'tmID', 'lgID', 'stint']]
                # drop duplicate playerIDs and keep first stint only
                # otherwise leaks mid-season team transfers
                    .sort_values(by=['playerID', 'tmID', 'stint'])
                    .drop_duplicates(subset=['playerID', 'tmID'], keep='first')
                    .assign(stint=0))

        teams_preseason = (pd.read_csv(path_teams)
                    .query('year == @year')
                    .loc[:, ['year', 'lgID', 'tmID', 'franchID', 'confID', 'name', 'arena']])

        return SeasonData(
            awards = pd.DataFrame(),
            coaches = coaches_preseason,
            players_teams = players_teams_preseason,
            teams = teams_preseason,
            series_post = pd.DataFrame(),
            teams_post = pd.DataFrame(),
            players = pd.read_csv(path_players) # <- independent of season
        )


#--------- --------- ---------
# Get postseason data for a year, to be used
# for evaluating the model against the predictions
#--------- --------- ---------

def get_postseason_data(
        year,
        path_series_post="dataset/series_post.csv",
        path_players_teams="dataset/players_teams.csv",
        path_coaches="dataset/coaches.csv",
        path_awards_players="dataset/awards_players.csv",
        path_teams_post="dataset/teams_post.csv",
        path_teams="dataset/teams.csv",
        path_players="dataset/players.csv"):

    df_series_post = pd.read_csv(path_series_post)
    df_players_teams = pd.read_csv(path_players_teams)
    df_coaches = pd.read_csv(path_coaches)
    df_awards_players = pd.read_csv(path_awards_players)
    df_teams_post = pd.read_csv(path_teams_post)
    df_teams = pd.read_csv(path_teams)
    df_players = pd.read_csv(path_players)

    return SeasonData(
        awards = df_awards_players[df_awards_players["year"] == year].copy(),
        coaches = df_coaches[df_coaches["year"] == year].copy(),
        players_teams = df_players_teams[df_players_teams["year"] == year].copy(),
        teams = df_teams[df_teams["year"] == year].copy(),
        series_post = df_series_post[df_series_post["year"] == year].copy(),
        teams_post = df_teams_post[df_teams_post["year"] == year].copy(),
        players = df_players
    )

#--------- --------- ---------
# Get historical data for a year, to
# be used for model training
#--------- --------- ---------

def get_historical_data(year,
                        path_series_post="dataset/series_post.csv",
                        path_players_teams="dataset/players_teams.csv",
                        path_coaches="dataset/coaches.csv",
                        path_awards_players="dataset/awards_players.csv",
                        path_teams_post="dataset/teams_post.csv",
                        path_teams="dataset/teams.csv",
                        path_players="dataset/players.csv"):
    
    df_series_post = pd.read_csv(path_series_post)
    df_players_teams = pd.read_csv(path_players_teams)
    df_coaches = pd.read_csv(path_coaches)
    df_awards_players = pd.read_csv(path_awards_players)
    df_teams_post = pd.read_csv(path_teams_post)
    df_teams = pd.read_csv(path_teams)
    df_players = pd.read_csv(path_players)

    return SeasonData(
        awards = df_awards_players[df_awards_players['year'] < year].copy(),
        coaches = df_coaches[df_coaches['year'] < year].copy(),
        players_teams = df_players_teams[df_players_teams['year'] < year].copy(),
        teams = df_teams[df_teams['year'] < year].copy(),
        series_post = df_series_post[df_series_post['year'] < year].copy(),
        teams_post = df_teams_post[df_teams_post['year'] < year].copy(),
        players = df_players
    )

#--------- --------- ---------
# Get conference winners for a given year,
# to be used for evaluating the model
#--------- --------- ---------

def get_winners_by_conference(df_teams, year):
    df_year = df_teams[df_teams['year'] == year].copy()
    df_year = df_year.sort_values(by=['confID', 'rank'])
    
    winners_by_conf = {}
    for conf in df_year['confID'].unique():
        winners_by_conf[conf] = df_year[df_year['confID'] == conf]['tmID'].tolist()
    
    return winners_by_conf

#--------- --------- ---------
# ...
#--------- --------- ---------

def get_season_with_preseason(year,
                              path_series_post="dataset/series_post.csv",
                              path_players_teams="dataset/players_teams.csv",
                              path_coaches="dataset/coaches.csv",
                              path_awards_players="dataset/awards_players.csv",
                              path_teams_post="dataset/teams_post.csv",
                              path_teams="dataset/teams.csv",
                              path_players="dataset/players.csv"):
    
  
    hist = get_historical_data(
        year=year,
        path_series_post=path_series_post,
        path_players_teams=path_players_teams,
        path_coaches=path_coaches,
        path_awards_players=path_awards_players,
        path_teams_post=path_teams_post,
        path_teams=path_teams,
        path_players=path_players
    )
    pre = None

    if year == 11:
        pre = get_preseason_dataYear11(
            path_coaches=path_coaches,
            path_players_teams=path_players_teams,
            path_teams=path_teams,
            path_players=path_players
        )
    else:
        pre = get_preseason_data(
            year=year,
            path_coaches=path_coaches,
            path_players_teams=path_players_teams,
            path_teams=path_teams,
            path_players=path_players
        )

    coaches_all = pd.concat([hist.coaches, pre.coaches], ignore_index=True)
    players_teams_all = pd.concat([hist.players_teams, pre.players_teams], ignore_index=True)
    teams_all = pd.concat([hist.teams, pre.teams], ignore_index=True)

    return SeasonData(
        awards = hist.awards,
        coaches = coaches_all,
        players_teams = players_teams_all,
        teams = teams_all,
        series_post = hist.series_post,
        teams_post = hist.teams_post,
        players = hist.players
    )

#--------- --------- ---------
# Utility to test parsing functions
#--------- --------- ---------

def main(year):
    preseason_data = get_preseason_data(year)
    postseason_data = get_postseason_data(year)

    # Print to CSV file
    preseason_data.coaches.to_csv(f"preseason_coaches_{year}.csv", index=False)
    postseason_data.coaches.to_csv(f"postseason_coaches_{year}.csv", index=False)

    print(f"Season data for year {year} saved to CSV files.")

