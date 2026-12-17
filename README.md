# CS 344 Final Project

By Crystal MV and Mandy P.

This project investigates data from IMDb, obtained [here](https://data.imdb.com/non-commercial-datasets/).

Data from IMDb should be placed in a folder at `/data/raw/{date}`, where `{date}` is the date that the data was downloaded (since it is refreshed daily). There are two main scripts: `/src/1_split_and_featurize.py`, which should be run first, and generates featurized data for all dates, based on a train/val/test split defined in that file for a specified date. Then the `/src/2_train.py` should be run to train all models on the architecture, as well as feature ablated models. Configuration is for now hardcoded in these scripts, and set to the parameters used in the paper, added as `/paper.pdf`, which is submitted as the final project for CS 344. This means, to run the code on new data, any instance of `DATE = "2026-11-14"` should be changed as appropriate. In the interest of time, we have left these values hardcoded.

Once the two scripts under `/src/` have been run, one can run `/plots/*/plot.py` to regenerate all plots used in the paper. Plots used in the paper, and more, are already included in the repository. Note that `/plots/shapley/` has an extra script called `compute_values.py` to compute Shapley values, as this takes longer.

This repository could certainly be cleaner, but we include here many of the things we tried while developing our paper. Look under `/playground/` for further exploration done.