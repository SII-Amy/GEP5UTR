# GEP5UTR

In mRNA-based therapeutics, N¹-methylpseudouridine (m¹Ψ) modification has been widely adopted to reduce immunogenicity and enhance translational efficiency. We developed GEP5UTR, a framework consisting of two complementary models: (1) a predictive model based on ESM-2 representations for estimating translational potential, and (2) a generative model trained from scratch for designing high-quality m¹Ψ-modified 5′UTR sequences. The performance of mRNAs containing GEP5UTR-designed 5′UTR sequences has been validated through both in vitro and in vivo experiments. Our framework provides new mechanistic insights and establishes a solid foundation for future studies on mRNA vaccine optimization and translational regulation.

<img width="2880" height="1810" alt="拼图_01" src="https://github.com/user-attachments/assets/418be87b-ded6-47b9-8765-e9918dc584e4" />

## File Structure

- Data: Contains the fixed-length and variable-length datasets used for training.
- Model: Contains the trained models for sequence generation and prediction, as well as the re-trained baseline models used for comparison.
- Scripts: Contains scripts and code files for training, evaluation, generation, and other related tasks.

## Installation

Create a conda environment.
```
conda create -n GEP5UTR python==3.8.20
conda activate GEP5UTR
```
In GEP5UTR environment, install the Python packages listed in the requirements.txt file.
`pip install -r requirements.txt`

## Training GEP5UTR

We provide training pipelines for both the predictive and generative models of GEP5UTR in:

GEP5UTR/Scripts/pre
GEP5UTR/Scripts/gen

These directories contain the scripts and configuration files required to train the translational prediction model and the m¹Ψ–5′UTR generative model from scratch.

## Using GEP5UTR for Translation Prediction and 5′UTR Design

To predict the MRL value of a given 5′UTR sequence using GEP5UTR, please refer to  `GEP5UTR/Scripts/pre/GEP5UTR-pre-len50.ipynb` and `GEP5UTR/Scripts/pre/GEP5UTR-pre-len-random.ipynb`.

To design the 5′UTR sequences, please refer to `GEP5UTR/Scripts/gen/GEP5UTR-gen-len50.py` and `GEP5UTR/Scripts/gen/GEP5UTR-gen-len-random.py`.
