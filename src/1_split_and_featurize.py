from pathlib import Path
from sklearn.model_selection import train_test_split

import pandas as pd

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
    for column in titles_train:
        # For now, we only need to impute on floats
        if not pd.api.types.is_float_dtype(titles_train[column]):
            continue

        # IMPORTANT: all datasets are imputed with the training mean
        mean = titles_train[column]
        for titles in all_titles:
            titles[column] = titles[column].fillna(mean)

    return all_titles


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

    movies_train, movies_val, movies_test = impute_missing_data(
        movies_train, movies_val, movies_test
    )

    genre_columns = [f"Genre_{genre}" for genre in all_genres]
    other_feature_columns = ["isAdult", "startYear", "runtimeMinutes", "numVotes", "averageRating"]
    all_feature_columns = genre_columns + other_feature_columns

    # This gets rid of any columns not included above
    movies_train[all_feature_columns].to_csv(FEATURIZED_DIR / "train.csv")
    movies_val[all_feature_columns].to_csv(FEATURIZED_DIR / "val.csv")
    movies_test[all_feature_columns].to_csv(FEATURIZED_DIR / "test.csv")


if __name__ == "__main__":
    main()
