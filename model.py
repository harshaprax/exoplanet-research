import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.inspection import permutation_importance
from scipy.stats import t

df = pd.read_csv("cleanData_2026-12-01.csv")

featuresA = ["pl_orbper"]
featuresB = ["pl_orbper", "st_teff", "st_rad", "st_mass", "st_met", "st_age"]
y = df["rocky"]
groups = df["hostname"]

seeds = [2, 3, 5, 7, 11]
results = []
for seed in seeds:
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (train,test) in enumerate(cv.split(df[featuresB], y, groups)):
        
        #rockyTest = y.iloc[test].sum()
        #trainHost = set(groups.iloc[train])
        #testHost = set(groups.iloc[test])
        #overlap = len(trainHost & testHost)
        #print(f"seed: {seed}, fold: {fold+1}, train: {len(train)}, test: {len(test)}, planets: {len(test) + len(train)}, rocky: {rockyTest} overlap: {overlap}")
        
        XaTrain = df[featuresA].iloc[train]
        XbTrain = df[featuresB].iloc[train]
        XaTest = df[featuresA].iloc[test]
        XbTest = df[featuresB].iloc[test]
        yTest = y.iloc[test]

        modelA = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1, class_weight="balanced")
        modelB = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1, class_weight="balanced")
        
        modelA.fit(XaTrain, y.iloc[train])
        modelB.fit(XbTrain, y.iloc[train])
        
        aPredictions = modelA.predict(XaTest)
        bPredictions = modelB.predict(XbTest)
        aProb = modelA.predict_proba(XaTest)[:, 1]
        bProb = modelB.predict_proba(XbTest)[:, 1]

        af1 = f1_score(yTest, aPredictions)
        bf1 = f1_score(yTest, bPredictions)
        aAUC = roc_auc_score(yTest, aProb)
        bAUC = roc_auc_score(yTest, bProb)
        f1Diff = bf1 - af1

        results.append({
            "seed": seed,
            "fold": fold + 1,
            "n_train": len(train),
            "n_test": len(test),
            "f1_A": af1, "f1_B": bf1,
            "auc_A": aAUC, "auc_B": bAUC,
            "f1_diff": f1Diff,
        })

dfResults = pd.DataFrame(results)
dfResults.to_csv("results.csv", index=False)