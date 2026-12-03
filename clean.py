import numpy as np
import pandas as pd

#Counting rows after each step
rowCount = {}

#loaded csv
df = pd.read_csv("rawExoplanetData.csv", comment="#")

#Dropping extra columns
toDrop = ["pl_orbpererr1", "pl_orbpererr2", 'pl_radeerr1', 'pl_radeerr2', 'st_tefferr1',
       'st_tefferr2', 'st_raderr1', 'st_raderr2', 'st_masserr1', 'st_masserr2', 'st_meterr1', 
       'st_meterr2','st_ageerr1', 'st_ageerr2', 'sy_gaiamag', 'sy_gaiamagerr1',
       'sy_gaiamagerr2']
df = df.drop(columns=toDrop)
rowCount["initial"] = len(df)

#Dataset only includes planets detected with transit method
df = df[df["tran_flag"] == 1].drop(columns="tran_flag")
rowCount["transit"] = len(df)

#Drops planets without necessary features
df = df.dropna(subset=["pl_rade"])
rowCount["planet radius"] = len(df)
df = df.dropna(subset=["pl_orbper"])
rowCount["orbital period"] = len(df)
df = df.dropna(subset=["st_teff"])
rowCount["star temperature"] = len(df)
df = df.dropna(subset=["st_mass"])
rowCount["star mass"] = len(df)
df = df.dropna(subset=["st_rad"])
rowCount["star radius"] = len(df)
df = df.dropna(subset=["st_met"])
rowCount["star metallicity"] = len(df)
df = df.dropna(subset=["st_age"])
rowCount["star age"] = len(df)

#drops planets that use limits
df = df[df["pl_orbperlim"] == 0].drop(columns="pl_orbperlim")
df = df[df["pl_radelim"] == 0].drop(columns = "pl_radelim")
df = df[df["st_tefflim"] == 0].drop(columns = "st_tefflim")
df = df[df["st_radlim"] == 0].drop(columns = "st_radlim")
df = df[df["st_masslim"] == 0].drop(columns = "st_masslim")
df = df[df["st_metlim"] == 0].drop(columns = "st_metlim")
df = df[df["st_agelim"] == 0].drop(columns = "st_agelim")
rowCount["limits"] = len(df)

#Drops planets without a Fe/H ratio
df = df[df["st_metratio"] == "[Fe/H]"]
rowCount["metal ratio"] = len(df)

#Create Label
df["rocky"] = (df["pl_rade"] < 1.6).astype(int)

rowCount["final"] = len(df)
print(f"Final number of planets: {len(df)}")
print(f"Final number of stars: {df["hostname"].nunique()}")
print(f"Rocky: {df["rocky"].sum()} ({round((df["rocky"].sum()/len(df))*100, 2)}%)")
print(f"Non-Rocky: {len(df) - df["rocky"].sum()} ({round(((len(df) - df["rocky"].sum())/len(df))*100, 2)}%)")
print(rowCount)
df.to_csv("cleanData_2026-12-01.csv", index=False)
