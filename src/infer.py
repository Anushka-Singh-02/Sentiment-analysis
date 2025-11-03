import torch
from transformers import AutoTokenizer
from model import HybridTransformer
import argparse

def predict(texts, ckpt='checkpoints/hybrid_imdb_final.pt', backbone='bert-base-uncased', device='cpu', num_labels=2):
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    inputs = tokenizer(texts, truncation=True, padding=True, return_tensors='pt')
    model = HybridTransformer(backbone_name=backbone, num_labels=num_labels)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device).eval()
    with torch.no_grad():
        logits, alphas = model(inputs['input_ids'].to(device), inputs['attention_mask'].to(device))
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    return probs, alphas.cpu().numpy(), tokenizer.convert_ids_to_tokens(inputs['input_ids'][0].tolist())

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, default='checkpoints/hybrid_imdb_final.pt')
    parser.add_argument('--backbone', type=str, default='bert-base-uncased')
    parser.add_argument('--text', type=str, default="I love this movie, it was fantastic!")
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--num_labels', type=int, default=2)
    args=parser.parse_args()
    p, a, toks = predict([args.text], ckpt=args.ckpt, backbone=args.backbone, device=args.device, num_labels=args.num_labels)
    print("Input:", args.text)
    print("Tokens:", toks)
    print("Probs:", p)
    print("Attention weights (per token):", a[0][:len(toks)])
