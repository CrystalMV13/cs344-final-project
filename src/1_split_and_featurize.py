from collections.abc import Callable, Iterable
from itertools import combinations_with_replacement
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path("data")

# Data date to use for training. Other dates are handled as extra sets, and use
# training data from this date to impute and scale features.
TRAIN_DATE = "2026-11-14"

# Given as proportions of the whole
VAL_SPLIT = 0.2
TEST_SPLIT = 0.2

# For reproducibility
RANDOM_STATE = 0

RAW_DIR = DATA_DIR / "raw"
FEATURIZED_DIR = DATA_DIR / "featurized"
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


def featurize_genres(titles: pd.DataFrame, all_genres: set[str] | None) -> None:
    """
    Featurizes the genres in an IMDb dataset by replacing the "genres" column
    with "Genre_{genre}" columns that give whether a title has that genre.

    Modifies the DataFrame inplace.

    Parameters
    ----------
    titles : pd.DataFrame
        A DataFrame containing a "genres" column.
    all_genres : set[str] | None
        A set of all genres to include. If None, this is determined by the
        "genres" column.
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

    titles.drop("genres", axis=1, inplace=True)


def impute_missing_data(titles_train: pd.DataFrame, *titles_other: pd.DataFrame) -> list[pd.Series]:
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

    Returns
    -------
    list[pd.Series]
        A list of Series objects, in the same order as the arguments, detailing
        the number of imputed
    """
    # For now imputing with the mean seems easiest. We'll do this with all
    # columns for now, and revisit if needed.
    all_titles = (titles_train,) + titles_other

    # These are the only features with missing data now
    columns_data_missing = [
        "runtimeMinutes",
        "startYear",
        "actorAverageRating",
        "writerAverageRating",
        "producerAverageRating",
        "directorAverageRating",
        "actorPageRank",
    ]

    # IMPORTANT: all datasets are imputed with the training mean
    means = titles_train[columns_data_missing].mean()

    imputed_counts = []
    for titles in all_titles:
        imputed_counts.append(titles[columns_data_missing].isna().sum())
        titles[columns_data_missing].fillna(means, inplace=True)

    return imputed_counts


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
    people = people[["nconst", "tconst"]].drop_duplicates()  # pyright: ignore[reportAssignmentType]

    # Keep the total nconsts for later
    all_nconsts = set(people["nconst"])

    # Calculate average ratings keep only people associated with movies in the given dataset
    people = people[people["tconst"].isin(movies.index)]  # pyright: ignore[reportAssignmentType, reportArgumentType]

    # Figure out who are in the given movies, so we can find the missing people
    nconsts_in_movies = set(people["nconst"])
    missing_nconsts = all_nconsts - nconsts_in_movies

    # Grab the rating for each movie, for each person. The same movie
    # will have multiple rows for multiple movies.
    # Any people who are not in the given `movies` dataset get NaN
    people[["movieRating", "numVotes"]] = movies.loc[
        people["tconst"], ["averageRating", "numVotes"]
    ].values  # row, col indexing
    # values pumpy array <--.loc gives series
    average_ratings = pd.Series(people.groupby("nconst")["movieRating"].mean())
    # Add in NaNs for people missing in `movies`
    average_ratings = pd.concat([average_ratings, pd.Series(np.nan, index=list(missing_nconsts))])

    # creates the weighted average of the ratings for each person,
    # where the weight is the number of votes for each movie
    weighted_sum = (people["movieRating"] * people["numVotes"]).groupby(people["nconst"]).sum()
    total_votes = people["numVotes"].groupby(people["nconst"]).sum()
    # now we find the weighted average by dividing the weighted sum by the total number of votes
    weighted_avg = pd.concat(
        [weighted_sum / total_votes, pd.Series(np.nan, index=list(missing_nconsts))]
    )

    return weighted_avg


def AvgPersonFeature(
    movies: pd.DataFrame, people: pd.DataFrame, feature_per_person: pd.Series
) -> pd.Series:
    """
    For each movie in `movies`, uses the people's features to
    calculate the average rating of the movie. The movie's associated feature
    is the mean of all the people in that movie.

    Parameters
    ----------
    movies : pd.DataFrame
        The movies across which to compute average ratings for each movie.
        MUST BE INDEXED BY `tconst`!
    people : pd.Series
        A DataFrame with at least two columns, `tconst` and `nconst`, detailing
        which people were in which movies *overall*.
    feaure_per_person : pd.Series
        A series indexed by an `nconst` giving the average feature that person
        obtained over movies in the training set. This could be e.g. that person's
        average rating of the movies they've been in, or their PageRank score.

    Returns
    -------
    pd.Series
        A Series of movies in the given `movies`, indexed by their `tconst`s, giving
        the average rating of that movie across the people associated with it in
        `people`.
    """
    # In case caller didn't drop duplicates, since we don't care here if one
    # person was in the same movie twice.
    people = people.loc[:, ["nconst", "tconst"]].drop_duplicates()

    # creates additional column in people dataframe that maps the nconst
    # to the average rating of that person
    people["personRating"] = feature_per_person[people["nconst"]].values  # pyright: ignore[reportAttributeAccessIssue]

    # calculate the average rating of the movie by grouping by
    # tconst and taking the mean of the personRating column
    movies_ratings = people.groupby("tconst")["personRating"].mean()

    # reindex to make sure all movies are included,
    #  even if they have no people associated with them
    movies_ratings = movies_ratings.reindex(movies.index)

    return pd.Series(movies_ratings)


def personPageRank(movies: pd.DataFrame, people: pd.DataFrame) -> pd.Series:
    """
    For each movie in `movies`, uses the people associated with it to calculate the PageRank
    score of each person.

    Parameters
    ----------
    movies : pd.DataFrame
        The movies across which to compute PageRank scores for each person.
        MUST BE INDEXED BY `tconst`!
    people : pd.DataFrame
        A DataFrame with at least two columns, `tconst` and `nconst`, detailing
        which people were in which movies *overall*.

    Returns
    -------
    pd.Series
        A Series of people in the given `people`, indexed by their `nconst`s, giving
        the PageRank score of that person across the movies they appeared in.
    """
    people = people.loc[:, ["nconst", "tconst"]].drop_duplicates()

    # Keep the total nconsts for later
    all_nconsts = set(people["nconst"])

    movies_tconsts = list(movies.index)

    # Keep only actors in training movies
    people = people.loc[people["tconst"].isin(pd.Series(movies_tconsts))]

    # Figure out who are in the given movies, so we can find the missing people
    nconsts_in_movies = set(people["nconst"])
    missing_nconsts = all_nconsts - nconsts_in_movies

    actor_graph = nx.Graph()
    # Connect actors who appeared in the same movie
    for tconst, group in people.groupby("tconst"):
        movie_actors = group["nconst"].tolist()

        for actor1, actor2 in combinations_with_replacement(movie_actors, 2):
            # Add connection
            movie_count = (
                actor_graph[actor1][actor2]["weight"]
                if (actor1, actor2) in actor_graph.edges
                else 0
            )

            # Update count by one
            actor_graph.add_edge(actor1, actor2, weight=movie_count + 1)

    # nx.pagerank returns a dictionary, for which pd.Series has a constructor
    actor_scores = pd.Series(nx.pagerank(actor_graph))

    # add missing actors with rank NaN
    return pd.concat([actor_scores, pd.Series(np.nan, index=list(missing_nconsts))])


def add_person_features(
    titles_train: pd.DataFrame,
    dates: Iterable[str],
    *titles_other: pd.DataFrame,
) -> None:
    """
    Adds the following features to all titles DataFrames, using learned data from
    titles_train:
      - actorAverageRating
      - writerAverageRating
      - producerAverageRating
      - directorAverageRating
      - actorPageRank

    This function finds the average rating each (actor, writer, producer, director)
    attained across titles they were involved with in the training set, and then
    finds each title's average rating based on the average of the average ratings
    of the (actor, writer, producer, director)s involved in that title.

    For the PageRank feature, the same process is run, but uses PageRank to assign
    each actor a value. Each movie gets the mean of this value for all its actors.

    Modifies the DataFrames inplace.

    Parameters
    ----------
    titles_train : pd.DataFrame
        The training set of titles.
    dates : Iterable[str]
        An iterable of dates that the data was downloaded in. This is used to load
        the principals dataset for all dates, allowing us to featurize other
        dates' data with the same training data.
    titles_other : pd.DataFrame
        Other DataFrames of titles to add the features to, using the training set.
    """
    all_titles = (titles_train,) + titles_other

    def load_principals(date: str) -> pd.DataFrame:
        return pd.read_csv(
            RAW_DIR / date / "title.principals.tsv.gz",
            delimiter="\t",
            usecols=np.array(["tconst", "nconst", "category"]),
        )

    def add_average_rating_feature(
        category_list: list[str],
        feature_name: str,
        person_feature_func: Callable[[pd.DataFrame, pd.DataFrame], pd.Series],
    ):
        """
        Helper function to calculate a feature for each person, based on their
        category. First filters people by being in the category list given
        (e.g. actor, actress, director, etc.), then finds the feature for
        each person with person_feature_func (this can be e.g. AvgPersonFeature
        or personPageRank). Then gives each titles dataframe a new feature with
        feature_name, which is the average of the person features for all the
        people of the given category involved in that movie.

        Parameters
        ----------
        category_list : list[str]
            Categories to filter people by.
        feature_name : str
            Name to give the engineered feature.
        person_feature_func : Callable[[pd.DataFrame, pd.DataFrame], pd.Series]
            Function to obtain the feature value for each person.
        """
        people_in_category = people.loc[people["category"].isin(category_list)]
        category_average_ratings = person_feature_func(titles_train, people_in_category)
        for titles in all_titles:
            titles[feature_name] = AvgPersonFeature(
                titles, people_in_category, category_average_ratings
            )

    print("Loading principals data to add engineered features...")
    all_principals = pd.concat([load_principals(date) for date in dates])
    people = all_principals.drop_duplicates()

    # category_list is what categories to consider as that role (e.g. writer, actor)
    # feature_name is what to call the associated feature
    for category_list, feature_name, person_feature_func in [
        (["actor", "actress"], "actorAverageRating", personAvgRating),
        (["writer"], "writerAverageRating", personAvgRating),
        (["producer"], "producerAverageRating", personAvgRating),
        (["director"], "directorAverageRating", personAvgRating),
        (["actor", "actress"], "actorPageRank", personPageRank),
    ]:
        print(f"Adding {feature_name}...")
        add_average_rating_feature(category_list, feature_name, person_feature_func)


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
    scaling_features = [
        "runtimeMinutes",
        "startYear",
        "numVotes",
        "actorAverageRating",
        "writerAverageRating",
        "producerAverageRating",
        "directorAverageRating",
        "actorPageRank",
    ]

    for feature in scaling_features:
        # IMPORTANT: all datasets are scaled with the training mean and stdev
        mean = titles_train[feature].mean()
        stdev = titles_train[feature].std()
        for titles in all_titles:
            titles.loc[:, feature] = (titles[feature] - mean) / stdev


def read_data(
    date: str, val_test_proportion: tuple[float, float] | None = None, keep_na_ratings: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | pd.DataFrame:
    """
    Reads raw data for a specific date. If given a val_test_proportion,
    splits the data into training, validation, and testing.

    This function joins the title basics data with the ratings data, and
    subsets only the movies in that dataset. Importantly, this function
    does not remove movies without ratings. This is so we can save a featurized
    copy of the data to make predictions on movies without ratings.

    Parameters
    ----------
    date : str
        The date to load data for
    val_test_proportion : tuple[float, float] | None, optional
        Proportion of the whole to allocate to validation and testing, where the
        rest will be left for training. If not given, returns one DataFrame.
        By default None
    keep_na_ratings : bool, optional
        Whether to keep titles without ratings. Filtering done before train/val/test
        split. By default True.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | pd.DataFrame
        The DataFrame(s) containing data about movies from their basics and ratings
        tables.
    """
    titles = pd.read_csv(
        RAW_DIR / date / "title.basics.tsv.gz",
        delimiter="\t",
        index_col="tconst",
        na_values=[r"\N"],
        low_memory=False,  # pandas complains about mixed data types without this
    )

    ratings = pd.read_csv(
        RAW_DIR / date / "title.ratings.tsv.gz",
        delimiter="\t",
        index_col="tconst",
        na_values=[r"\N"],
        low_memory=False,
    )

    titles = titles.join(ratings)

    # We are keeping only movies for our analysis
    titles = titles[titles["titleType"] == "movie"]

    if not keep_na_ratings:
        print("Removing titles without ratings...")
        titles.dropna(subset="averageRating", inplace=True)  # pyright: ignore[reportCallIssue]

    # These are not automatically floats bc a couple reality tv episodes have their genre as
    # runtimeMinutes
    titles["runtimeMinutes"] = titles["runtimeMinutes"].astype(float)

    if val_test_proportion:
        val_split, test_split = val_test_proportion
        titles_train, titles_test = train_test_split(
            titles, test_size=test_split, random_state=RANDOM_STATE
        )
        titles_train, titles_val = train_test_split(
            titles_train, test_size=val_split / (1 - test_split), random_state=RANDOM_STATE
        )
        return pd.DataFrame(titles_train), pd.DataFrame(titles_val), pd.DataFrame(titles_test)
    else:
        return pd.DataFrame(titles)


def main() -> None:
    all_dates = {path.name for path in RAW_DIR.glob("*/")}

    print("Loading data from raw directory...")
    titles_train, titles_val, titles_test = read_data(
        TRAIN_DATE, (VAL_SPLIT, TEST_SPLIT), keep_na_ratings=False
    )
    titles_all_dates: list[pd.DataFrame] = [pd.DataFrame(read_data(date)) for date in all_dates]
    all_titles_minus_train = [titles_val, titles_test] + titles_all_dates
    all_titles = [titles_train] + all_titles_minus_train

    # We can look across training, validation, and testing for the data
    all_genres = get_genres(pd.concat([titles_train, titles_val, titles_test]))

    # Featurize genres to capture all genres, even if they aren't in a movie.
    # This is fine since they'll just have 0s for that column
    print("Featurizing genres...")
    for titles in all_titles:
        featurize_genres(titles, all_genres=all_genres)

    add_person_features(titles_train, all_dates, *all_titles_minus_train)

    # We'll scale before imputing, so stdev comes from the original variance, not imputed
    print("Scaling and imputing data...")
    scale_data(titles_train, *all_titles_minus_train)
    imputed_counts = impute_missing_data(titles_train, *all_titles_minus_train)

    genre_columns = [f"Genre_{genre}" for genre in all_genres]
    other_feature_columns = [
        "isAdult",
        "startYear",
        "runtimeMinutes",
        "numVotes",
        "actorAverageRating",
        "writerAverageRating",
        "producerAverageRating",
        "directorAverageRating",
        "actorPageRank",
        "averageRating",
    ]
    all_feature_columns = genre_columns + other_feature_columns

    (FEATURIZED_DIR / TRAIN_DATE).mkdir(parents=True, exist_ok=True)

    # This gets rid of any columns not included above
    print("Saving training, test, and validation data...")
    titles_train[all_feature_columns].to_csv(FEATURIZED_DIR / TRAIN_DATE / "train.csv")
    titles_val[all_feature_columns].to_csv(FEATURIZED_DIR / TRAIN_DATE / "val.csv")
    titles_test[all_feature_columns].to_csv(FEATURIZED_DIR / TRAIN_DATE / "test.csv")

    print("Saving training, test, and validation imputation counts...")
    imputed_counts[0].to_csv(FEATURIZED_DIR / TRAIN_DATE / "train-imputed-counts.csv")
    imputed_counts[1].to_csv(FEATURIZED_DIR / TRAIN_DATE / "val-imputed-counts.csv")
    imputed_counts[2].to_csv(FEATURIZED_DIR / TRAIN_DATE / "test-imputed-counts.csv")

    print("Saving other data versions...")
    for date, imputed, titles in zip(all_dates, imputed_counts[3:], titles_all_dates):
        (FEATURIZED_DIR / date).mkdir(parents=True, exist_ok=True)
        imputed.to_csv(FEATURIZED_DIR / date / "all-imputed-counts.csv")
        titles[all_feature_columns].to_csv(FEATURIZED_DIR / date / "all.csv")


if __name__ == "__main__":
    main()
