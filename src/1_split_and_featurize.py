from pathlib import Path
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np


DATA_DIR = Path("data")

DATE = "2026-11-14"

# Given as proportions of the whole
VAL_SPLIT = 0.2
TEST_SPLIT = 0.2

# For reproducibility
RANDOM_STATE = 0

RAW_DIR = DATA_DIR / "raw" / DATE
FEATURIZED_DIR = DATA_DIR / "featurized" / DATE
FEATURIZED_DIR.mkdir(exist_ok=True, parents=True)


def get_genres(titles: pd.DataFrame) -> set[str]:
    """
    Gets all genres in a dataset of IMDb titles.

    Parameters
    ----------
    titles : pd.DataFrame
        The titles to look through

    Returns
    -------
    set[str]
        A set of all genres contained in the dataset.
    """
    all_genres = set()
    for genres in titles["genres"]:
        # Skip titles that mark their pd as "NA", which should be a "float" to pandas.
        if pd.isna(genres):
            continue
        all_genres |= set(genres.split(","))

    return all_genres


def featurize_genres(titles: pd.DataFrame, all_genres: set[str] | None) -> pd.DataFrame:
    """
    Featurizes the genres in an IMDb dataset by replacing the "genres" column
    with "Genre_{genre}" columns that give whether a title has that genre.

    Parameters
    ----------
    titles : pd.DataFrame
        A DataFrame containing a "genres" column.
    all_genres : set[str] | None
        A set of all genres to include. If None, this is determined by the
        "genres" column.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing no "genres" column, but many "Genre_{genre}" columns.
    """
    if all_genres is None:
        all_genres = get_genres(titles)

    for genre in all_genres:
        column_name = f"Genre_{genre}"

        # Use loc here because pandas complains if we just set movies[column_name]
        titles.loc[:, column_name] = (
            titles["genres"]
            .map(lambda genres: not pd.isna(genres) and genre in genres.split(","))
            .astype(int)
        )

    # Get rid of the genres column
    return titles.drop("genres", axis=1)


def impute_missing_data(titles_train: pd.DataFrame, *titles_other: pd.DataFrame) -> None:
    """
    Employs (possibly feature-specialized) methods to impute missing data. Titles
    data should already be split into training and other here, so we can prevent
    data leakage.

    Imputation is done inplace.

    Parameters
    ----------
    titles_train : pd.DataFrame
        The training dataset.
    *titles_other : pd.DataFrame
        Other datasets, e.g. validation and testing. Assumed here to have the
        same columns as titles_train.
    """
    # For now imputing with the mean seems easiest. We'll do this with all
    # columns for now, and revisit if needed.
    all_titles = (titles_train,) + titles_other

    # These are the only features with missing data now
    columns_data_missing = [
        "runtimeMinutes",
        "startYear",
    ]

    for column in columns_data_missing:
        # IMPORTANT: all datasets are imputed with the training mean
        mean = titles_train[column].mean()
        for titles in all_titles:
            titles.loc[:, column] = titles[column].fillna(mean)


def personAvgRating(movies: pd.DataFrame, people: pd.DataFrame) -> pd.Series:
    """
    For each person in `people`, calculates the average rating each person obtains
    across the movies they've been in in `movies` in the dataset.

    Parameters
    ----------
    movies : pd.DataFrame
        The movies across which to compute average ratings for each person.
        MUST BE INDEXED BY `tconst`!
    people : pd.DataFrame
        The people to compute average ratings for.
        This should have two columns: "nconst", "tconst". Specifying specific
        people (e.g. only actors) should be done outside this function.

    Returns
    -------
    pd.Series
        A Series of people in the given `movies`, indexed by their `nconst`s, giving
        the weighted average rating of that person across the movies they've been in in
        `movies`.
    """
    # In case caller didn't drop duplicates, since we don't care here if one
    # person was in the same movie twice.
    people = people[["nconst", "tconst"]].drop_duplicates() 

    # Keep the total nconsts for later
    all_nconsts = set(people["nconst"])

    # Calculate average ratings keep only people associated with movies in the given dataset
    people = people[people["tconst"].isin(movies.index)]

    # Figure out who are in the given movies, so we can find the missing people
    nconsts_in_movies = set(people["nconst"])
    missing_nconsts = all_nconsts - nconsts_in_movies

    # Grab the rating for each movie, for each person. The same movie
    # will have multiple rows for multiple movies.
    # Any people who are not in the given `movies` dataset get NaN
    people[["movieRating", "numVotes"]] = movies.loc[people["tconst"], ["averageRating", "numVotes"]].values #row, col indexing
    #values pumpy array <--.loc gives series
    average_ratings = people.groupby("nconst")["movieRating"].mean()
    # Add in NaNs for people missing in `movies`
    average_ratings = pd.concat([average_ratings, pd.Series(np.nan, index=list(missing_nconsts))])


    # creates the weighted average of the ratings for each person, 
    # where the weight is the number of votes for each movie
    weighted_sum = (people["movieRating"] * people["numVotes"]).groupby(people["nconst"]).sum()
    total_votes = people["numVotes"].groupby(people["nconst"]).sum()
    # now we find the weighted average by dividing the weighted sum by the total number of votes
    weighted_avg = pd.concat([weighted_sum / total_votes, pd.Series(np.nan, index=list(missing_nconsts))])

    return weighted_avg


def AvgMovieRating(movies: pd.DataFrame, people: pd.DataFrame) -> pd.Series:
    """
    For each movie in `movies`, uses the people's average ratings to
    calculate the average rating of the movie.

    Parameters
    ----------
    movies : pd.DataFrame
        The movies across which to compute average ratings for each movie.
        MUST BE INDEXED BY `tconst`!
    people : pd.DataFrame
        The people to compute average ratings for.
        This should have two columns: "nconst", "tconst". Specifying specific
        people (e.g. only actors) should be done outside this function.

    Returns
    -------
    pd.Series
        A Series of movies in the given `movies`, indexed by their `tconst`s, giving
        the average rating of that movie across the people associated with it in
        `people`.

    """
    person_ratings = personAvgRating(movies, people)

    # In case caller didn't drop duplicates, since we don't care here if one
    # person was in the same movie twice.
    people = people[["nconst", "tconst"]].drop_duplicates()

    # creates additional column in people dataframe that maps the nconst
    # to the average rating of that person
    people["personRating"] = people["nconst"].map(person_ratings)

    # calculate the average rating of the movie by grouping by
    # tconst and taking the mean of the personRating column
    movies_ratings = people.groupby("tconst")["personRating"].mean()

    # reindex to make sure all movies are included,
    #  even if they have no people associated with them
    movies_ratings = movies_ratings.reindex(movies.index)

    return movies_ratings


def scale_data(titles_train: pd.DataFrame, *titles_other: pd.DataFrame) -> None:
    """
    Scales any columns of data that should be scaled. Specifically, that should be:
    - runtimeMinutes
    - startYear
    - numVotes
    - *AvgRating
    - actorPageRankPopularity

    Scaling is done inplace.

    Parameters
    ----------
    titles_train : pd.DataFrame
        The training dataset.
    *titles_other : pd.DataFrame
        Other datasets, e.g. validation and testing. Assumed here to have the
        same columns as titles_train.
    """
    all_titles = (titles_train,) + titles_other

    # We just need to scale the continuous features
    # TODO: add engineered features here when added
    scaling_features = ["runtimeMinutes", "startYear", "numVotes"]

    for feature in scaling_features:
        # IMPORTANT: all datasets are scaled with the training mean and stdev
        mean = titles_train[feature].mean()
        stdev = titles_train[feature].std()
        for titles in all_titles:
            titles.loc[:, feature] = (titles[feature] - mean) / stdev


def main() -> None:
    titles = pd.read_csv(
        RAW_DIR / "title.basics.tsv.gz",
        delimiter="\t",
        index_col="tconst",
        na_values=[r"\N"],
    )

    ratings = pd.read_csv(
        RAW_DIR / "title.ratings.tsv.gz",
        delimiter="\t",
        index_col="tconst",
        na_values=[r"\N"],
    )

    all_genres = get_genres(titles)
    data = titles.join(ratings)

    movies = data[data["titleType"] == "movie"]

    # These are not automatically floats bc a couple reality tv episodes have their genre as
    # runtimeMinutes
    movies["runtimeMinutes"] = movies["runtimeMinutes"].astype(float)

    # We want to keep only movies with ratings for our analysis
    movies = movies[~pd.isna(movies["averageRating"])]

    # Featurize genres to capture all genres, even if they aren't in a movie.
    # This is fine since they'll just have 0s for that column
    movies = featurize_genres(movies, all_genres=all_genres)

    movies_train, movies_test = train_test_split(
        movies, test_size=TEST_SPLIT, random_state=RANDOM_STATE
    )
    movies_train, movies_val = train_test_split(
        movies_train, test_size=VAL_SPLIT / (1 - TEST_SPLIT), random_state=RANDOM_STATE
    )

    # We'll scale before imputing, so stdev comes from the original variance, not imputed
    scale_data(movies_train, movies_val, movies_test)
    impute_missing_data(movies_train, movies_val, movies_test)

    genre_columns = [f"Genre_{genre}" for genre in all_genres]
    other_feature_columns = ["isAdult", "startYear", "runtimeMinutes", "numVotes", "averageRating"]
    all_feature_columns = genre_columns + other_feature_columns

    # This gets rid of any columns not included above
    movies_train[all_feature_columns].to_csv(FEATURIZED_DIR / "train.csv")
    movies_val[all_feature_columns].to_csv(FEATURIZED_DIR / "val.csv")
    movies_test[all_feature_columns].to_csv(FEATURIZED_DIR / "test.csv")


if __name__ == "__main__":
    main()
