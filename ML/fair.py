"""Helpers for Worksheet 12.1, A Fair Test (Fall 2026).

Students read the code in the worksheet but not this file. It adds two things to beyond.py
(WS 11.2):

    show_tree(model, X, y)            now also draws the credit trees (labels default / paid)
    try_depths(train, test, features) trains one tree at each depth from 1 to 20 on `train`,
                                      prints the share right on train and on test, and plots
                                      both lines, with the "paid for everyone" guesser on test
                                      as a dashed line

The worksheet loads credit.csv itself (ML/make_credit.py) and splits it with
train_test_split, so every screen gets a different split. Typical numbers (five splits,
29,532 customers, features credit_limit, age, months_late, last_payment): depths 1 to 8 score
about 0.82 on both; depth 20 about 0.91 on train and 0.76 on test, below the guesser's 0.78.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import beyond
from beyond import *          # noqa: F401,F403  (show_tree, DecisionTreeClassifier, pd, ...)
from sklearn.model_selection import train_test_split  # noqa: F401

beyond.POSITIVE.append("default")
_OTHER = {"sick": "well", "survived": "died", "default": "paid"}


def _pos_neg(labels):
    # beyond._pos_neg looks up its fallback eagerly, so it fails on a label it doesn't know
    labels = [str(v) for v in labels]
    pos = next(p for p in beyond.POSITIVE if p in labels)
    neg = next((v for v in labels if v != pos), _OTHER[pos])
    return pos, neg


beyond._pos_neg = _pos_neg


def try_depths(train, test, features):
    """Train a tree at each depth 1 to 20 and compare its score on train and on test."""
    depths = list(range(1, 21))
    on_train = []
    on_test = []
    for depth in depths:
        model = DecisionTreeClassifier(max_depth=depth)
        model.fit(train[features], train["default"])
        on_train.append(model.score(train[features], train["default"]))
        on_test.append(model.score(test[features], test["default"]))
    print("depth   right on train   right on test")
    for depth, a, b in zip(depths, on_train, on_test):
        print(f"{depth:5d}   {a:14.2f}   {b:13.2f}")
    guesser = (test["default"] == "paid").mean()
    plt.figure(figsize=(8, 4.5))
    plt.plot(depths, on_train, marker="o", label="right on train (the practice problems)")
    plt.plot(depths, on_test, marker="s", label="right on test (the real exam)")
    plt.axhline(guesser, color="gray", linestyle="--", label="say \"paid\" for everyone, on test")
    plt.xticks(depths)
    plt.xlabel("max_depth (how many questions the tree may ask)")
    plt.ylabel("share right")
    plt.title("One tree, twenty depths")
    plt.legend()
    plt.show()
