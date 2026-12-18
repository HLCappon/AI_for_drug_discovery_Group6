from rdkit import Chem          
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from clustering import butina_clustering
from binary_fingerprints import smiles_list

for i in range(20):
        labels = butina_clustering(smiles_list, i*0.05 + 0.05)
        sizes = [len(c) for c in labels]
        singletons = 0
        for i in range(len(sizes)):
            if sizes[i] == 1:
                singletons += 1 
        print(singletons)

        
        plt.figure()
        plt.bar(range(len(sizes)), sizes)
        plt.xlabel("Cluster label")
        plt.ylabel("Number of ligands per cluster")
        plt.title(f"Threshold = {i}, Number of clusters = {len(sizes)}")
        plt.show()
        