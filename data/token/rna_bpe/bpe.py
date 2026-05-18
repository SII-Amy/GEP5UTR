from tokenizers import ByteLevelBPETokenizer
import os
import pandas as pd

# Prepare data
rna_sequences = pd.read_csv('../5utr_len50.csv')['utr'].values.flatten().tolist()

# Write RNA sequences to a text file
with open("rna_sequences.txt", "w") as f:
    for sequence in rna_sequences:
        f.write(sequence + "\n")

# Initialize BPE tokenizer
tokenizer = ByteLevelBPETokenizer()

# Train BPE tokenizer
tokenizer.train("rna_sequences.txt", vocab_size=761, min_frequency=2, special_tokens=[
    "<pad>",
    "<s>",
    "</s>",
    "<unk>",
    "<mask>"])

# Save tokenizer model
os.makedirs("rna_bpe", exist_ok=True)
tokenizer.save_model("rna_bpe", "rna_bpe_model")

# Load tokenizer model
loaded_tokenizer = ByteLevelBPETokenizer.from_file(vocab_filename="./rna_bpe/rna_bpe_model-vocab.json",
                                                   merges_filename="./rna_bpe/rna_bpe_model-merges.txt")

# Tokenize RNA sequences
max_l = 0
encoded_sequences = []
for sequence in rna_sequences:
    encoded_sequence = loaded_tokenizer.encode(sequence).ids
    # for i in encoded_sequence:
    #     if i < 261:
    #         decode = loaded_tokenizer.decode(encoded_sequence)
    #         print(i)
    if len(encoded_sequence)>max_l:
        max_l=len(encoded_sequence)
    # encoded_sequences.append(encoded_sequence)
print(max_l)

