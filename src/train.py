import argparse, os, torch
from torch.utils.data import DataLoader
from transformers import AdamW
from model import HybridTransformer
from dataset import SentimentDatasetPrep
from utils import set_seed, compute_metrics
from datasets import load_dataset
import tqdm
import numpy as np

def collate_fn(batch):
    # default dataset already returns tensors when set_format('torch') is used
    return {k: v for k, v in batch.items()}

def train_epoch(model, loader, optim, device):
    model.train()
    losses = []
    all_preds, all_labels = [], []
    for batch in tqdm.tqdm(loader):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        optim.zero_grad()
        logits, _ = model(input_ids, attention_mask)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()
        optim.step()
        losses.append(loss.item())
        all_preds.append(logits.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())
    preds = np.concatenate(all_preds, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    metrics = compute_metrics(preds, labels)
    return np.mean(losses), metrics

@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        logits, _ = model(input_ids, attention_mask)
        all_preds.append(logits.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())
    preds = np.concatenate(all_preds, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    return compute_metrics(preds, labels)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backbone', default='bert-base-uncased')
    parser.add_argument('--dataset', default='imdb', choices=['imdb','semeval'])
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--save_dir', default='checkpoints')
    parser.add_argument('--max_len', type=int, default=128)
    parser.add_argument('--small', action='store_true', help='run on small subset for quick tests')
    args = parser.parse_args()

    set_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    prep = SentimentDatasetPrep(model_name=args.backbone, max_len=args.max_len)
    if args.dataset == 'imdb':
        ds = prep.prepare_imdb(small=args.small)
        num_labels = 2
    else:
        ds = prep.prepare_semeval(small=args.small)
        num_labels = 3

    # tokenization + format
    ds_tokenized = {}
    ds_tokenized['train'] = prep.to_torch(ds['train'])
    ds_tokenized['test']  = prep.to_torch(ds['test'])

    train_loader = DataLoader(ds_tokenized['train'], batch_size=args.batch, shuffle=True)
    test_loader  = DataLoader(ds_tokenized['test'], batch_size=args.batch)

    model = HybridTransformer(backbone_name=args.backbone, num_labels=num_labels)
    model.to(device)

    optim = AdamW(model.parameters(), lr=2e-5)

    os.makedirs(args.save_dir, exist_ok=True)
    best_val_f1 = 0.0
    for epoch in range(args.epochs):
        loss, train_metrics = train_epoch(model, train_loader, optim, device)
        val_metrics = eval_epoch(model, test_loader, device)
        print(f"Epoch {epoch}: loss={loss:.4f} train={train_metrics} val={val_metrics}")
        # save checkpoint
        ckpt = os.path.join(args.save_dir, f'hybrid_{args.dataset}_epoch{epoch}.pt')
        torch.save(model.state_dict(), ckpt)
        if val_metrics.get('f1_macro',0) > best_val_f1:
            best_val_f1 = val_metrics.get('f1_macro',0)
            torch.save(model.state_dict(), os.path.join(args.save_dir, f'hybrid_{args.dataset}_best.pt'))
    # also save a 'small' named checkpoint for easy inference
    torch.save(model.state_dict(), os.path.join(args.save_dir, f'hybrid_{args.dataset}_final.pt'))
    print('Training complete. Checkpoints saved to', args.save_dir)

if __name__ == '__main__':
    main()
