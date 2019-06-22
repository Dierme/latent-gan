# -*- coding: utf-8 -*-

import argparse
import json

from rdkit import Chem

from latent_gan.autoencoder import autoencoder


def encode(model_path, smiles_file, output_smiles_file_path=None):
    """Encoding smile strings into latent vectors that are used to train GAN.

    :param model_path:
    :param smiles_file:
    :param output_smiles_file_path:
    :return:
    """
    model = autoencoder.load_model_from_path(model_path)

    # Input SMILES
    smiles_in = []
    with open(smiles_file, "r") as file:
        line = file.readline()
        while line:
            smiles_in.append(line.strip('\n'))
            line = file.readline()

    # MUST convert SMILES to binary mols for the model to accept them (it re-converts them to SMILES internally)
    mols_in = [Chem.rdchem.Mol.ToBinary(Chem.MolFromSmiles(smiles)) for smiles in smiles_in]
    latent = model.transform(model.vectorize(mols_in))

    # Writing JSON data
    with open(output_smiles_file_path, 'w') as f:
        json.dump(latent.tolist(), f)

    print('Success!')
    return


def main():
    parser = argparse.ArgumentParser(description="Load and train a model")

    parser.add_argument("--model_path", "-p", help="The path to the model.", type=str, required=True)
    parser.add_argument("--smiles-file", "-sf", help="The path to a data file.", type=str, required=True)
    parser.add_argument("--output_smiles_file_path", "-o", help="Prefix to the folder to save output smiles.", type=str)

    args = {k: v for k, v in vars(parser.parse_args()).items() if v is not None}
    encode(**args)


if __name__ == "__main__":
    main()
