import os
import random
import time
import torch
import argparse
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from torch.optim import AdamW, Adam
from torch.nn.parallel import DistributedDataParallel
from transformers import get_scheduler, GPT2Config
from torch.utils.data import Dataset, DataLoader
from transformers.models.gpt2 import GPT2LMHeadModel
from transformers import BertTokenizer
from torch.nn import CrossEntropyLoss
from early_stop.pytorchtools import EarlyStopping
from tokenizers import ByteLevelBPETokenizer

class MyDataset(Dataset):
    def __init__(self, data_list):
        self.data_list = data_list

    def __getitem__(self, index):
        input_ids = self.data_list[index]

        return input_ids

    def __len__(self):
        return len(self.data_list)


def setup_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', default="gpt2通用中文模型", type=str, help='')
    parser.add_argument('--vocab_path', default="gpt2通用中文模型/vocab.txt", type=str, help='')
    parser.add_argument('--save_model_path', default="save_model", type=str, help='')
    parser.add_argument('--final_model_path', default="final_model", type=str, help='')
    parser.add_argument('--train_raw_path', default='train_raw_data.txt', type=str, help='')
    parser.add_argument('--eval_raw_path', default='test_raw_data.txt', type=str, help='')
    parser.add_argument('--batch_size', default=128, type=int, required=False, help='batch size')
    parser.add_argument('--epochs', default=50, type=int, required=False, help='epochs')
    parser.add_argument('--warmup_steps', default=8000, type=int, required=False, help='warm up steps')
    parser.add_argument('--lr', default=1e-4, type=float, required=False, help='learn rate')
    parser.add_argument('--max_grad_norm', default=1.0, type=float, required=False)
    parser.add_argument('--log_step', default=10, type=int, required=False, help='print log steps')
    return parser.parse_args()


def load_model(model_path, vocab_path):
    model = GPT2LMHeadModel(config=model_config)
    tokenizer = BertTokenizer(vocab_file=vocab_path)
    return model, tokenizer


def calculate_loss_and_accuracy(outputs, labels, device):
    logits = outputs.logits
    # Shift so that tokens < n predict n
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous().to(device)

    # Flatten the tokens
    loss_fct = CrossEntropyLoss(ignore_index=0, reduction='sum')
    loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

    _, preds = shift_logits.max(dim=-1)
    not_ignore = shift_labels.ne(0)
    num_targets = not_ignore.long().sum().item()

    correct = (shift_labels == preds) & not_ignore
    correct = correct.float().sum()

    accuracy = correct / num_targets
    loss = loss / num_targets
    return loss, accuracy


def collate_fn(batch):
    input_ids = []
    input_lens_list = [len(w) for w in batch]
    max_input_len = max(input_lens_list)
    for btc_idx in range(len(batch)):
        input_len = len(batch[btc_idx])
        # Pad sequences to the fixed length
        padded_seq = batch[btc_idx] + [0] * (max_input_len - input_len) if input_len < max_input_len else batch[btc_idx][:max_input_len]
        input_ids.append(padded_seq)
    
    return torch.tensor(input_ids, dtype=torch.long)


def data_loader(args, train_data_path, tokenizer, shuffle):
    data_list = []
    train_data = pd.read_csv(train_data_path, header=None)['utr'].values.flatten().tolist()
    print("数据总行数:{}".format(len(train_data)))


    for data_i in tqdm(train_data):
        data_list.append(tokenizer.encode(data_i, truncation=True, max_length=60, return_special_tokens_mask=True))
        
    dataset = MyDataset(data_list)
    dataloader = DataLoader(dataset=dataset,
                            batch_size=args.batch_size,
                            shuffle=shuffle,
                            collate_fn=collate_fn)

    return dataloader


def train(args, model, dataloader,eval_dataloader):
    num_training_steps = args.epochs * len(dataloader)
    optimizer = AdamW(model.parameters(), lr=args.lr)
    lr_scheduler = get_scheduler(
        name="linear",
        optimizer=optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=num_training_steps
    )
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Training on {device}")
    model.to(device)
    batch_steps = 0

    for epoch in range(args.epochs):
        model.train()
        print("\n")
        print("***********")
        print(optimizer.state_dict()['param_groups'][0]['lr'])
        print("***********")
        print("\n")
        for batch in tqdm(dataloader):
            batch_steps += 1
            inputs = {"input_ids": batch.to(device)}
            outputs = model(**inputs, labels=batch.to(device))
            loss, acc = calculate_loss_and_accuracy(outputs, batch.to(device), device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

            if batch_steps % args.log_step == 0:
                print("train epoch {}/{}, batch {}/{}, loss {}, accuracy {}".format(
                    epoch, args.epochs,
                    batch_steps,
                    num_training_steps,
                    loss, acc,
                ))


        model_to_save = model.module if hasattr(model, 'module') else model
        model_to_save.save_pretrained(args.final_model_path)

        evaluate(model,eval_dataloader, args=args)

    torch.save(model, os.path.join(args.final_model_path, 'UTR_GPT.pt'))


def evaluate(model, dataloader, args):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    model.to(device)
    model.eval()
    loss_list, acc_list = [], []
    batch_steps = 0
    early_stopping = EarlyStopping(patience=5, verbose=False)

    with torch.no_grad():
        for batch in tqdm(dataloader):
            batch_steps += 1
            inputs = {"input_ids": batch.to(device)}
            outputs = model(**inputs, labels=batch.to(device))
            loss, acc = calculate_loss_and_accuracy(outputs, batch.to(device), device)
            loss_list.append(float(loss))
            acc_list.append(float(acc))
 

    epoch_loss = np.mean(loss_list)
    early_stopping(epoch_loss, model, args.save_model_path)

    print("loss: {},".format(np.mean(loss_list)),
          "accuracy: {}.".format(np.mean(acc_list)))


def predict(args, text=""):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model, _ = load_model(args.save_model_path, args.vocab_path)
    model.to(device)
    model.eval()
    time1 = time.time()
    max_length = 60
    input_ids = []
    input_ids.extend(tokenizer.encode(text))
    wenan = ""
    for i in range(max_length):
        input_tensor = torch.tensor([input_ids])
        inputs = {"input_ids": input_tensor.to(device)}
        outputs = model(**inputs)
        logits = outputs.logits
        last_token_id = int(np.argmax(logits[0][-1].detach().to('cpu').numpy()))
        if last_token_id == tokenizer.sep_token_id:
            break
        last_token = tokenizer.convert_ids_to_tokens(last_token_id)
        input_ids.append(last_token_id)
        wenan += last_token
    print("time cost: {}".format(time.time() - time1))
    print(text)
    print(wenan)


def get_parameter_number(model):
    total_num = sum(p.numel() for p in model.parameters())
    trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'Total': total_num, 'Trainable': trainable_num}


if __name__ == '__main__':
    args = setup_args()
    args.model_path, args.vocab_path = '', '/GEP5UTR/data/token/codon_vocab.txt'
    args.train_raw_path = '/GEP5UTR/data/5utr_len50.csv'

    tokenizer = ByteLevelBPETokenizer.from_file(vocab_filename="/GEP5UTR/data/token/rna_bpe/rna_bpe_model-vocab.json",
        merges_filename="/GEP5UTR/data/token/rna_bpe/rna_bpe_model-merges.txt")
    tokenizer.bos_token_id = 1
    tokenizer.eos_token_id = 2

    model_config = GPT2Config(
        architectures=["GPT2LMHeadModel"], 
        model_type="GPT2LMHeadModel",  
        vocab_size=761,
        n_positions=60,
        n_ctx=100,
        n_embd=768,
        n_layer=12,
        n_head=8,
        bos_token_id=1,  
        eos_token_id=2,  
        pad_token_id=0, 
        mask_token_id=4, 

        task_specific_params={
            "text-generation": {
                "do_sample": True,
                "max_length": 60
            }
        }
    )
    model = GPT2LMHeadModel(config=model_config)
    
    df = pd.read_csv(args.train_raw_path)
    df = df.sort_values(by=['total'], ascending=False).reset_index(drop=True)
    df = df.loc[:220000 - 1, ['utr', 'total', 'rl']]

    data_list = []

    for data_i in tqdm(df['utr']):

        encoded_sequence = [1]
        encoded_sequence.extend(tokenizer.encode(data_i).ids)
        encoded_sequence.extend([2])

        data_list.append(encoded_sequence)
    random.shuffle(data_list)

    n_split = len(data_list)//11
    eval_data =data_list[:n_split]
    train_data = data_list[n_split:]

    dataset_train = MyDataset(train_data)
    dataset_eval = MyDataset(eval_data)

    train_dataloader = DataLoader(dataset=dataset_train,
                            batch_size=args.batch_size,
                            shuffle=True,
                            collate_fn=collate_fn)

    eval_dataloader = DataLoader(dataset=dataset_eval,
                            batch_size=args.batch_size,
                            shuffle=False,
                            collate_fn=collate_fn)
    train(args, model, train_dataloader, eval_dataloader)
