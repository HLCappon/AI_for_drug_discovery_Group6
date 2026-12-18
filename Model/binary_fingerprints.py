from feature_extraction import create_fingerpint_ligand, create_smiles_amino_lists
from rdkit import DataStructs

file = "koff_data_clean.csv" #Curated dataset without outliers
smiles_list = create_smiles_amino_lists(file)[0] #Extracts a list of smiles from the curated data file for data splitting

def binary_fingerprint_generator(smiles):
    """Turns smiles into binary fingerprints
    
    Converts the Morgan fingerprint of every smile in a binary fingerprint and adds them to a list

    Parameters
    ----------
    smiles: list of str
        The SMILES representation of the ligand/molecule. 

    Returns
    -------
    list
        A list containing the binary fingerprints of all the smiles
        
    """
    binary_fingerprint_list = []

    for smile in smiles:
        fingerprint = create_fingerpint_ligand(smile)
        binary_fingerprint = DataStructs.CreateFromBitString(''.join(map(str, (fingerprint > 0).astype(int))))
        binary_fingerprint_list.append(binary_fingerprint)

    return binary_fingerprint_list