import torch
import csv
import argparse
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from transformers import GPT2LMHeadModel
import torch.nn.functional as F
from tokenizers import ByteLevelBPETokenizer


def setup_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', default=256, type=int, required=False, help='batch size')
    return parser.parse_args()


def decode(matrix):
    chars = []
    for i in matrix:
        if i == '</s>': break
        chars.append(i.upper())
    seq = "".join(chars)
    return seq


def predict_(model, tokenizer, batch_size):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model.eval()
    model.to(device)
    max_length = 100
    input_ids = [1]
    input_length = len(input_ids)

    input_tensor = torch.zeros(batch_size, input_length).long()
    input_tensor[:] = torch.tensor(input_ids)
    Seq_list = []
    finished = torch.zeros(batch_size, input_length).byte().to(device)
    
    for i in range(max_length):
        inputs = {"input_ids": input_tensor.to(device)}
        outputs = model(**inputs)
        logits = outputs.logits
        logits = F.softmax(logits[:, -1, :])

        last_token_id = torch.multinomial(logits, 1)
        EOS_sampled = (last_token_id == tokenizer.eos_token_id)
        finished = torch.ge(finished + EOS_sampled, 1)
        if torch.prod(finished) == 1:
            break

        last_token = tokenizer.decode_batch(last_token_id.tolist())
        input_tensor = torch.cat((input_tensor, last_token_id.detach().to('cpu')), 1)
        Seq_list.append(last_token)
    
    Seq_list = np.array(Seq_list).T
    return Seq_list


if __name__ == '__main__':
    args = setup_args()

    tokenizer = ByteLevelBPETokenizer.from_file(
        vocab_filename="/GEP5UTR/data/token/rna_bpe/rna_bpe_model-vocab.json",
        merges_filename="/GEP5UTR/data/token/rna_bpe/rna_bpe_model-merges.txt"
    )
    tokenizer.bos_token_id = 1
    tokenizer.eos_token_id = 2

    output = []
    Seq_all = []
    model = GPT2LMHeadModel.from_pretrained('/GEP5UTR/Model/gen/GEP5UTR-gen-len-random')

    for i in range(9):
        Seq_list = predict_(model, tokenizer, 30)
        Seq_all.extend(Seq_list)

    output = [decode(j) for j in Seq_all]
    pd.DataFrame(output).to_csv('270_UTR_random.csv', index=False, header=False, sep=' ')
