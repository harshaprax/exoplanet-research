import pandas as pd
import numpy as np
from scipy.stats import t

df = pd.read_csv("results.csv")

meanF1a = df["f1_A"].mean()
stdF1a = df["f1_A"].std()

meanF1b = df["f1_B"].mean()
stdF1b = df["f1_B"].std()

meanAucA = df["auc_A"].mean()
stdAuca = df["auc_A"].std()

meanAUCb = df["auc_B"].mean()
stdAUCb = df["auc_B"].std()

meanF1Diff = df["f1_diff"].mean()
stdF1Diff = df["f1_diff"].std()

meanTest = df["n_test"].mean()
meanTrain = df["n_train"].mean()

correction = (1/25) + (meanTest/meanTrain)
se = (np.sqrt(correction*df["f1_diff"].var()))
tStat = meanF1Diff/se
pValue = 2*t.sf(abs(tStat), 24)
tCrit = t.ppf(0.975, 24)
lower = meanF1Diff - tCrit * se
upper = meanF1Diff + tCrit * se

if (pValue>0.05):
    print(f"Adding host-star properties did not significantly improve F1 (mean difference {round(meanF1Diff,3)}, 95% CI [{round(lower,3)}, {round(upper,3)}], t(24) = {round(tStat,3)}, p = {round(pValue,3)})")
else:
    print(f"Adding host-star properties significantly improved F1 (mean difference {round(meanF1Diff,3)}, 95% CI [{round(lower,3)}, {round(upper,3)}], t(24) = {round(tStat,3)}, p = {round(pValue,5)})")