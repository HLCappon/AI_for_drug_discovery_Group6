import pandas as pd
import numpy as np

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

import protpy as pp

import torch
from transformers import AutoTokenizer, AutoModel

df = pd.read_parquet("featuresData.parquet", columns=["morgan_ctd", "pkoff"])

#Kies welke feature-combinatie je wilt gebruiken voor je model
X = np.vstack(df["morgan_ctd"].values)
Y = df["pkoff"].values

#2. Opslaan als Parquet (vereist 'pyarrow' of 'fastparquet')
df.to_parquet("newData1.parquet", engine="pyarrow", compression="zstd", index=False)

#3. Controleer of alles identiek terugkomt
df_check = pd.read_parquet("newData1.parquet")
print("Gelijk aantal rijen en kolommen:", df.shape == df_check.shape)

print(X.shape, Y.shape)
