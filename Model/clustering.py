import numpy as np
from rdkit import DataStructs
from rdkit.ML.Cluster import Butina
from binary_fingerprints import binary_fingerprint_generator, smiles_list

def butina_clustering(smiles, distance_threshold):
    """Makes clusters of molecules

    Computes the similarity between two binary fingerprints using the Tanimoto similtarity. 
    Uses Butina.Clusterdata to make clusters of the data that is similar enough, which is determined
    by the distance threshold. 

    Parameters
    ----------
    smiles: list of str
        The SMILES representation of the ligand/molecule. 

    distance_threshold: float
        A number between 0 and 1

    Returns
    -------
    tuple of tuple of int
        One subtuple for every cluster, with the indexes of the ligands of that cluster.
        The first number in the tuple is the cluster centroid.

    """
    distances = []
    binary_fingerprint_list = binary_fingerprint_generator(smiles)
    for i in range(1, len(binary_fingerprint_list)):
        similarities = DataStructs.BulkTanimotoSimilarity(binary_fingerprint_list[i], binary_fingerprint_list[:i])
        distances.extend([1 - sim for sim in similarities])

    clusters = Butina.ClusterData(distances, len(binary_fingerprint_list), distance_threshold, isDistData=True)

    return(clusters)

def get_cluster_labels(splits):
    """Converts clusters into one cluster label for every single ligand
    
    Uses the global smiles_list to determine the length of the output

    Parameters
    ----------
    splits: tuple of tuples of int
        Output of butina_clustering: the indexes of the ligands of every cluster.

    Returns
    -------
    numpy.ndarray of int
        Array with the same length of smiles_list. The position i gives the number
        of the cluster the ligand with that index belongs to.
    """
    cluster_labels = np.full(len(smiles_list), -1)
    for cluster_id, cluster in enumerate(splits):
        for idx in cluster:
            cluster_labels[idx] = cluster_id

    return cluster_labels