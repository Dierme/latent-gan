# Latent-GAN

An implementation of the Latent-GAN from the [publication](https://chemrxiv.org/s/29e0d04638865e1e0aff)

This project is done by Oleksii Prykhodko and Simon Johansson at AstraZeneca under the supervision of 
Hongming Chen.

The extensive documentation and the _requirements.txt_ are coming soon.

**Note!** currently the project does not containing the autoencoder because
we used one from currently unpublished work. But the Latent-gan can work with any autoencoder.
To run the project now you would have to tinker the _encode.py_ and the _decode.py_ a bit
to match the interface of the of your autoencoder.
A stub and an interface will be added soon to give an example of autoencoder and how it's used. 

## Installation

Because this package requires PyTorch, if you are running Windows, 
you should first install it by following its official documentation
at https://github.com/pytorch/pytorch#install-pytorch.

The code and its dependencies can be downloaded and installed from GitHub with:

```bash
$ pip install git+https://github.com/Dierme/latent-gan.git
```

It can be installed in development mode with:

```bash
$ git clone https://github.com/Dierme/latent-gan.git
$ cd latent-gan
$ pip install -e .
```

## Description

### Workflow

To begin working with Latent-GAN you should have a trained autoencoder
and a SMILES file. Put the autoencoder in the _autoencoder_ folder and the SMILES file into the
_data_ folder.

Installation of `latent_gan` also add several command line interfaces from
which the following commands can be run.

#### Encoding

First, encode SMILES using the `latent-gan-encode`. That will give you a file with
latent vectors. Now you are ready to train a GAN.

#### Creating a Model

Use `latent-gan-create` to create and save the model.

#### Training a Model

After that run `latent-gan-train`, providing the latent vector path and the
model path. When model is trained the script will sample default amount of
latent vectors. However, you may sample more using `latent-gan-sample`.

#### Decoding

Once you have a file with generated latent vectors, you can decode it to
SMILES using the `latent-gan-decode`.
