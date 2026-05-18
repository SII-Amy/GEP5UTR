import os
import argparse
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, AdamW, get_scheduler
from sklearn import preprocessing
from sklearn.metrics import r2_score
from torch import nn
import joblib
import math
import random
import time

# Try to import peft for LoRA; if not present we'll skip LoRA
try:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    HAVE_PEFT = True
except Exception as e:
    HAVE_PEFT = False

# -------------------------
# Dataset & Collation
# -------------------------
class MyDataset(Dataset):
    def __init__(self, input_ids_list, labels_list):
        self.input_ids_list = input_ids_list
        self.labels_list = labels_list

    def __len__(self):
        return len(self.input_ids_list)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids_list[idx],
            "labels": np.array(self.labels_list[idx], dtype=np.float32)
        }

def get_collate_fn(tokenizer):
    """
    collate_fn: pad sequences in batch to same length, return tensors
    Assumes input sequences are lists of token ids (python int lists).
    """
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def collate(batch):
        input_ids = [torch.tensor(x["input_ids"], dtype=torch.long) for x in batch]
        labels = [torch.tensor(x["labels"], dtype=torch.float32) for x in batch]

        max_len = max([t.shape[0] for t in input_ids])
        padded = []
        attention_masks = []
        for t in input_ids:
            pad_len = max_len - t.shape[0]
            if pad_len > 0:
                padded.append(torch.cat([t, torch.full((pad_len,), pad_id, dtype=torch.long)]))
                attention_masks.append(torch.cat([torch.ones(t.shape[0], dtype=torch.long), torch.zeros(pad_len, dtype=torch.long)]))
            else:
                padded.append(t)
                attention_masks.append(torch.ones_like(t))
        input_ids_tensor = torch.stack(padded, dim=0)
        attention_mask_tensor = torch.stack(attention_masks, dim=0)
        labels_tensor = torch.stack(labels, dim=0).view(-1, 1)  # ensure shape (B,1)

        return {
            "input_ids": input_ids_tensor,
            "attention_mask": attention_mask_tensor,
            "labels": labels_tensor
        }

    return collate

# -------------------------
# Args
# -------------------------
def setup_args():
    parser = argparse.ArgumentParser(description="random_lora finetune")
    # paths
    parser.add_argument('--model_path', type=str, default='/GEP5UTR/Model/pre/GEP5UTR-pre-len50/pre_model_40epochs.pt', help='pretrained model path (torch.save object)')
    parser.add_argument('--vocab_path', type=str, default='/GEP5UTR/data/token/codon_vocab.txt')
    parser.add_argument('--train_raw_path', type=str, default='/GEP5UTR/data/5utr_len_random.csv')
    parser.add_argument('--human_val_path', type=str, default='/GEP5UTR/data/human_val_all.csv')
    parser.add_argument('--random_val_path', type=str, default='/GEP5UTR/data/random_val_all.csv')
    parser.add_argument('--final_model_path', type=str, default='./finetuned_model_randomUTRs_25epochs')
    parser.add_argument('--save_model_path', type=str, default=None)  # will be set to final_model_path/checkpoint if None

    # training hyperparams
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--warmup_steps', type=int, default=500)
    parser.add_argument('--log_step', type=int, default=10)
    parser.add_argument('--accum_steps', type=int, default=1, help='gradient accumulation steps')
    parser.add_argument('--use_lora', action='store_true', help='use LoRA via peft if available')
    parser.add_argument('--lora_r', type=int, default=16)
    parser.add_argument('--lora_alpha', type=int, default=32)
    parser.add_argument('--lora_dropout', type=float, default=0.05)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--accumulate_eval', action='store_true', help='accumulate predictions for eval to reduce memory usage')
    parser.add_argument('--early_stop_patience', type=int, default=0, help='if >0 enable early stopping with this patience (epochs)')
    parser.add_argument('--reduce_lr_on_plateau', action='store_true', help='use ReduceLROnPlateau on avg_r2')
    parser.add_argument('--num_workers', type=int, default=4)
    args = parser.parse_args()
    if args.save_model_path is None:
        args.save_model_path = os.path.join(args.final_model_path, "checkpoint")
    return args

# -------------------------
# Training loop (integrated LoRA support)
# -------------------------
def train_on_external_val(args, model, train_loader, test_loader, human_val_loader, random_val_loader, tokenizer, scaler):
    """
    Train loop that integrates LoRA (optional) and preserves the required log format.
    Replaces the original training loop with the random_lora logic while keeping validation & saving behavior.
    """
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    model.to(device)

    # If use_lora requested, try to wrap model with PEFT LoRA
    if args.use_lora:
        print("✅ LoRA fine-tuning enabled")
        try:
            lora_config = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                target_modules=["query", "value"],  # Simplified to most common attention module
                lora_dropout=args.lora_dropout,
                bias="none",
                task_type="SEQ_CLS"
            )
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()
        except Exception as e:
            print(f"⚠️ LoRA injection failed: {e}")
            print("→ Falling back to full parameter fine-tuning.")
    else:
        print("⚙️ LoRA not enabled, using full parameter training")
    # Only train parameters that require grad (LoRA will set only adapter params to require_grad)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr)

    num_training_steps = args.epochs * len(train_loader)
    lr_scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=num_training_steps)

    if args.reduce_lr_on_plateau:
        scheduler_plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=1, verbose=True)
    else:
        scheduler_plateau = None

    criterion = nn.MSELoss()

    best_avg_r2 = -float('inf')
    epochs_no_improve = 0
    global_step = 0

    # training loop
    for epoch in range(args.epochs):
        model.train()
        print("\n")
        print("***********")
        print("\n")

        epoch_iterator = tqdm(train_loader, desc=f"Epoch {epoch}")
        running_loss = 0.0

        for step, batch in enumerate(epoch_iterator, start=1):
            global_step += 1
            # Move to device
            x = batch["input_ids"].to(device)
            y = batch["labels"].to(device)

            # Forward
            # Some models expect different call signatures; we try model(x) then model(input_ids=...)
            try:
                outputs = model(x)
                # If model returns a tuple or object, try to pull logits/pred
                if hasattr(outputs, "logits"):
                    preds = outputs.logits
                elif isinstance(outputs, (tuple, list)):
                    preds = outputs[0]
                else:
                    preds = outputs
            except Exception:
                try:
                    outputs = model(input_ids=x, attention_mask=batch.get("attention_mask", None))
                    if hasattr(outputs, "logits"):
                        preds = outputs.logits
                    elif isinstance(outputs, (tuple, list)):
                        preds = outputs[0]
                    else:
                        preds = outputs
                except Exception as e:
                    raise RuntimeError(f"Model forward failed. Ensure your model accepts input_ids tensors. Error: {e}")

            # Ensure preds shape compatible with y: (B,1) or (B,)
            if preds.dim() == 2 and preds.shape[1] == 1:
                preds_tensor = preds.view(-1, 1)
            elif preds.dim() == 1:
                preds_tensor = preds.view(-1, 1)
            elif preds.dim() == 2 and preds.shape[1] != 1:
                # If model outputs multi-dim, reduce to single scalar (mean)
                preds_tensor = preds.mean(dim=1, keepdim=True)
            else:
                preds_tensor = preds

            loss = criterion(preds_tensor, y)
            loss = loss / args.accum_steps
            loss.backward()
            running_loss += loss.item() * args.accum_steps

            if (step % args.accum_steps) == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # compute R2 on this batch for logging (use cpu numpy)
            try:
                R_square = r2_score(y.detach().cpu().numpy(), preds_tensor.detach().cpu().numpy())
            except Exception:
                R_square = float('nan')

            # Logging: keep exactly the requested format
            if global_step % args.log_step == 0:
                # Print: train epoch {}/{}, step {}/{}, loss {}, R-squared {}
                print("train epoch {}/{}, step {}/{}, loss {}, R-squared {}".format(
                    epoch, args.epochs,
                    global_step,                    
                    num_training_steps,             
                    float(loss.item() * args.accum_steps), R_square
                ))

        # End of epoch -> evaluate on human and random validation sets
        def eval_r2(dataloader):
            model.eval()
            preds_list = []
            labels_list = []
            with torch.no_grad():
                for b in dataloader:
                    xb = b["input_ids"].to(device)
                    yb = b["labels"].to(device)
                    try:
                        out = model(xb)
                        if hasattr(out, "logits"):
                            o = out.logits
                        elif isinstance(out, (tuple, list)):
                            o = out[0]
                        else:
                            o = out
                    except Exception:
                        out = model(input_ids=xb, attention_mask=b.get("attention_mask", None))
                        if hasattr(out, "logits"):
                            o = out.logits
                        elif isinstance(out, (tuple, list)):
                            o = out[0]
                        else:
                            o = out

                    # reduce to (B,1)
                    if o.dim() == 2 and o.shape[1] == 1:
                        o_tensor = o.view(-1, 1)
                    elif o.dim() == 1:
                        o_tensor = o.view(-1, 1)
                    elif o.dim() == 2 and o.shape[1] != 1:
                        o_tensor = o.mean(dim=1, keepdim=True)
                    else:
                        o_tensor = o
                    preds_list.extend(o_tensor.detach().cpu().numpy())
                    labels_list.extend(yb.detach().cpu().numpy())
            # compute r2
            try:
                r2 = r2_score(np.array(labels_list), np.array(preds_list))
            except Exception:
                r2 = float('nan')
            return r2

        r2_human = eval_r2(human_val_loader)
        r2_random = eval_r2(random_val_loader)
        avg_r2 = (r2_human + r2_random) / 2.0
        print(f"✅ Epoch {epoch} - human R²: {r2_human:.4f}, random R²: {r2_random:.4f}, avg: {avg_r2:.4f}")

        # scheduler_plateau step if used
        if scheduler_plateau is not None:
            # scheduler expects a metric to maximize -> pass avg_r2
            scheduler_plateau.step(avg_r2)

        # Save best model (state_dict)
        if avg_r2 > best_avg_r2:
            best_avg_r2 = avg_r2
            epochs_no_improve = 0
            # ensure save dir exists
            os.makedirs(args.save_model_path, exist_ok=True)
            save_path = os.path.join(args.save_model_path, "best_model.pt")
            try:
                torch.save(model.state_dict(), save_path)
            except Exception:
                torch.save(model, save_path)  # fallback: save entire model
            print(f"📌 Best model saved at epoch {epoch}, avg R² = {avg_r2:.4f}")
        else:
            epochs_no_improve += 1

        # early stopping
        if args.early_stop_patience > 0 and epochs_no_improve >= args.early_stop_patience:
            print(f"⏱ Early stopping triggered at epoch {epoch} (no improve for {epochs_no_improve} epochs).")
            break

    # Load best and save final artifact
    best_path = os.path.join(args.save_model_path, "best_model.pt")
    if os.path.exists(best_path):
        try:
            model.load_state_dict(torch.load(best_path, map_location=device))
            print("✅ Loaded best model state_dict for final save.")
        except Exception:
            try:
                model = torch.load(best_path, map_location=device)
                print("✅ Loaded best model object for final save.")
            except Exception as e:
                print("⚠️ Failed to load best model for final save:", e)

    os.makedirs(args.final_model_path, exist_ok=True)
    final_path = os.path.join(args.final_model_path, "MRL_predictor.pt")
    try:
        torch.save(model, final_path)
    except Exception:
        # fallback: save state_dict
        torch.save(model.state_dict(), final_path + ".state_dict")
    print(f"✅ Final best model saved to {args.final_model_path}")

# -------------------------
# Helper: load external val dataset
# -------------------------
def load_val_dataset(csv_path, tokenizer, scaler, batch_size=64):
    df = pd.read_csv(csv_path)
    sequences = df["utr"].astype(str).tolist()
    labels = df["rl"].tolist()

    input_ids = [tokenizer.encode(list(seq), truncation=False, return_special_tokens_mask=True) for seq in sequences]
    labels = scaler.transform(np.array(labels).reshape(-1, 1))

    dataset = MyDataset(input_ids, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=get_collate_fn(tokenizer))

# -------------------------
# Main entry
# -------------------------
def main():
    args = setup_args()

    os.makedirs(args.final_model_path, exist_ok=True)
    os.makedirs(args.save_model_path, exist_ok=True)

    # tokenizer
    tokenizer = BertTokenizer(vocab_file=args.vocab_path)
    # ensure special token ids set
    tokenizer.bos_token_id = tokenizer.cls_token_id
    tokenizer.eos_token_id = tokenizer.sep_token_id
    collate_fn = get_collate_fn(tokenizer)

    # load training csv, sample & split
    df = pd.read_csv(args.train_raw_path)
    df = df.loc[:, ['utr', 'rl']]
    all_data = df['utr'].astype(str).tolist()
    all_label = df['rl'].tolist()

    # encode sequences
    print("🔁 Encoding sequences...")
    data_list = [tokenizer.encode(list(seq), truncation=False, return_special_tokens_mask=True) for seq in tqdm(all_data)]
    label_list = all_label

    total = len(data_list)
    test_num = int(0.1 * total)

    x_test = data_list[:test_num]
    y_test = label_list[:test_num]
    x_train = data_list[test_num:]
    y_train = label_list[test_num:]

    # standardize labels
    scaler = preprocessing.StandardScaler()
    scaler.fit(np.array(y_train).reshape(-1, 1))
    joblib.dump(scaler, filename=os.path.join(args.final_model_path, "scaler.pkl"))

    y_train = scaler.transform(np.array(y_train).reshape(-1, 1))
    y_test = scaler.transform(np.array(y_test).reshape(-1, 1))

    # datasets & loaders
    train_dataset = MyDataset(x_train, y_train)
    test_dataset = MyDataset(x_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=args.num_workers)

    # external validation loaders
    human_val_loader = load_val_dataset(args.human_val_path, tokenizer, scaler)
    random_val_loader = load_val_dataset(args.random_val_path, tokenizer, scaler)

    # load model (your previous model file)
    print(f"🔰 Commencing fine-tuning from pretrained model: {args.model_path}...")
    model = torch.load(args.model_path, map_location=args.device)

    # run training
    train_on_external_val(args, model, train_loader, test_loader, human_val_loader, random_val_loader, tokenizer, scaler)

if __name__ == "__main__":
    main()



