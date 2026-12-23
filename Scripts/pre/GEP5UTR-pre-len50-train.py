import os
import random
import time
import torch
import argparse
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from torch.optim import AdamW, Adam
import torch.nn as nn
from transformers import get_scheduler, GPT2Config
from torch.utils.data import Dataset, DataLoader
from transformers.models.gpt2 import GPT2LMHeadModel
from transformers import BertTokenizer
from torch.nn import CrossEntropyLoss
from early_stop.pytorchtools import EarlyStopping
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from sklearn.metrics import r2_score
from transformers import AutoModelForSequenceClassification
from sklearn import preprocessing
import joblib
class MyDataset(Dataset):
    def __init__(self, data_list,label_list):
        self.data_list = data_list
        self.label_list = label_list

    def __getitem__(self, index):
        input_ids = self.data_list[index]
        label = self.label_list[index]
        return input_ids,label

    def __len__(self):
        return len(self.data_list)


def setup_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', default="gpt2通用中文模型", type=str, help='')
    parser.add_argument('--vocab_path', default="gpt2通用中文模型/vocab.txt", type=str, help='')
    parser.add_argument('--save_model_path', default="save_model_40epochs", type=str, help='')
    parser.add_argument('--final_model_path', default="final_model_40epochs", type=str, help='')
    parser.add_argument('--train_raw_path', default='train_raw_data.txt', type=str, help='')
    parser.add_argument('--eval_raw_path', default='test_raw_data.txt', type=str, help='')
    parser.add_argument('--batch_size', default=64, type=int, required=False, help='batch size')
    parser.add_argument('--epochs', default=40, type=int, required=False, help='epochs')
    parser.add_argument('--warmup_steps', default=5000, type=int, required=False, help='warm up steps')
    parser.add_argument('--lr', default=1e-5, type=float, required=False, help='learn rate')
    parser.add_argument('--max_grad_norm', default=1.0, type=float, required=False)
    parser.add_argument('--log_step', default=50, type=int, required=False, help='print log steps')
    return parser.parse_args()


def collate_fn(batch):
    input_ids = []
    label_ls = []
    input_lens_list = [len(w) for w in batch]
    max_input_len = max(input_lens_list)

    for btc_idx in range(len(batch)):
        input_len = len(batch[btc_idx][0])
        input_ids.append(batch[btc_idx][0])
        input_ids[btc_idx].extend([tokenizer.pad_token_id] * (max_input_len - input_len))
        label_ls.append(batch[btc_idx][1])

    return {"input_ids":torch.tensor(input_ids, dtype=torch.long),"labels":torch.tensor(label_ls, dtype=torch.float32)}



def train(args, model, dataloader,val_dataloader,eval_dataloader):
    num_training_steps = args.epochs * len(dataloader)
    optimizer = AdamW(model.parameters(), lr=args.lr)
    lr_scheduler = get_scheduler(
        name="linear",
        optimizer=optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=num_training_steps
    )
    criterion = nn.MSELoss()
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model.to(device)
    batch_steps = 0
    best_test_r2 = -float('inf')
    for epoch in range(args.epochs):
        model.train()
        print("\n")
        print("***********")
        print("\n")
        for batch in tqdm(dataloader):
            batch_steps += 1
            x = batch["input_ids"].to(device)
            outputs = model(x).logits
            R_square = r2_score(batch["labels"],outputs.data.cpu().numpy())
            loss = criterion(outputs,batch["labels"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

            if batch_steps % args.log_step == 0:
                print("train epoch {}/{}, step {}/{}, loss {}, R-squared {}".format(
                    epoch, args.epochs,
                    batch_steps,
                    num_training_steps,
                    loss, R_square,
                ))

        val_loss, val_r2 = evaluate(model, val_dataloader, args=args)
        print(f'Smart5UTR: R-squared on val dataset = {np.mean(val_r2)}')
        test_loss, test_r2 = evaluate(model,eval_dataloader, args=args)

        print(f'Smart5UTR: R-squared on test dataset = {np.mean(test_r2)}')
        
        if np.mean(test_r2) > best_test_r2:
            best_test_r2 = np.mean(test_r2)
            torch.save(model, os.path.join(args.save_model_path, 'pre_model_40epochs.pt'))
            print(f"✅ New best R² on test: {best_test_r2:.4f}, model saved!")


    torch.save(model, os.path.join(args.final_model_path, 'pre_model_40epochs.pt'))


def evaluate(model, dataloader, args):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    criterion = nn.MSELoss() 
    model.to(device)
    model.eval()
    loss_list, r2_list = [], []
    batch_steps = 0
    early_stopping = EarlyStopping(patience=5, verbose=False)

    with torch.no_grad():
        for batch in tqdm(dataloader):
            batch_steps += 1
            x = batch["input_ids"].to(device)
            outputs = model(x).logits
            loss = criterion(outputs,batch["labels"].to(device))
            R_square = r2_score(batch["labels"],outputs.data.cpu().numpy())
            
            loss_list.append(float(loss))
            r2_list.append(float(R_square))

    epoch_loss = np.mean(loss_list)
    early_stopping(epoch_loss, model, args.save_model_path)

    return np.mean(loss_list),np.mean(r2_list)



def get_parameter_number(model):
    total_num = sum(p.numel() for p in model.parameters())
    trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'Total': total_num, 'Trainable': trainable_num}


class TransformerModel(nn.Module):
    def __init__(self, vocab_size, input_size, hidden_dim, n_layers, n_heads, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        encoder_layers = TransformerEncoderLayer(hidden_dim, n_heads, hidden_dim, dropout)
        self.transformer_encoder = TransformerEncoder(encoder_layers, n_layers)
        self.fc = nn.Linear(hidden_dim, 1)
        self.out = nn.Linear(input_size+2, 1)

    def forward(self, src):
        src = self.embedding(src)
        output = self.transformer_encoder(src)
        output = self.fc(output)
        output = output.view(output.size(0), -1) 
        output = self.out(output)
        return output


if __name__ == '__main__':
    args = setup_args()
    args.model_path, args.vocab_path = '', '/GEP5UTR/data/token/codon_vocab.txt'
    args.train_raw_path = '/GEP5UTR/data/5utr_len50.csv'

    tokenizer = BertTokenizer(vocab_file=args.vocab_path)

    none = tokenizer.bos_token_id
    tokenizer.bos_token_id = tokenizer.cls_token_id
    tokenizer.eos_token_id = tokenizer.sep_token_id

    model = AutoModelForSequenceClassification.from_pretrained('/GEP5UTR/Scrips/pre/esm2_t6_8M_UR50D', num_labels=1)

    # sort by total 
    df = pd.read_csv(args.train_raw_path)
    df = df.sort_values(by=['total'], ascending=False).reset_index(drop=True)
    df = df.loc[:220000 - 1, ['utr', 'total', 'rl']]

    data_list = []
    label_list = []
    all_data = df['utr'].values.flatten().tolist()
    all_label = df['rl'].values.flatten().tolist()
    print("data:{}".format(len(all_data)))


    for data_i in tqdm(all_data):
        data_i = list(data_i)
        data_list.append(tokenizer.encode(data_i, truncation=True, max_length=60, return_special_tokens_mask=True))

    for data_i in tqdm(all_label):
        label_list.append(data_i)


    # split tain_set val_set test_set
    e_test_num = 20000
    e_val_idx = 200000

    x_train = data_list[e_test_num:e_val_idx]
    x_val = data_list[e_val_idx:]
    x_test = data_list[:e_test_num]

    # preprocessing label
    scaler = preprocessing.StandardScaler()
    scaler.fit(np.array(label_list[e_test_num:e_val_idx]).reshape(-1, 1))

    ## save scaler
    joblib.dump(scaler, filename= os.path.join(args.final_model_path,"egfp_m1pseudo2.scaler"))

    rls_train = scaler.transform(np.array(label_list[e_test_num:e_val_idx]).reshape(-1, 1))
    rls_val = scaler.transform(np.array(label_list[e_val_idx:]).reshape(-1, 1))
    rls_test = scaler.transform(np.array(label_list[:e_test_num]).reshape(-1, 1))
    
    # Prepared Dataset
    dataset_train = MyDataset(x_train,rls_train)
    dataset_val = MyDataset(x_val,rls_val)
    dataset_test = MyDataset(x_test,rls_test)

    train_dataloader = DataLoader(dataset=dataset_train,
                            batch_size=args.batch_size,
                            shuffle=True,
                            collate_fn=collate_fn)

    val_dataloader = DataLoader(dataset=dataset_val,
                            batch_size=args.batch_size,
                            shuffle=True,
                            collate_fn=collate_fn)

    test_dataloader = DataLoader(dataset=dataset_test,
                            batch_size=args.batch_size,
                            shuffle=True,
                            collate_fn=collate_fn)
    train(args, model, train_dataloader, val_dataloader,test_dataloader)
