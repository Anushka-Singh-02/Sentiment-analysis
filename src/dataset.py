from datasets import load_dataset
from transformers import AutoTokenizer
import numpy as np

class SentimentDatasetPrep:
    def __init__(self, model_name='bert-base-uncased', max_len=128):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.max_len = max_len

    def prepare_imdb(self, small=False, small_train=2000, small_test=1000):
        ds = load_dataset('imdb')
        if small:
            ds['train'] = ds['train'].shuffle(seed=42).select(range(min(small_train, len(ds['train']))))
            ds['test']  = ds['test'].shuffle(seed=42).select(range(min(small_test, len(ds['test']))))
        return ds

    def prepare_semeval(self, small=False, small_train=2000, small_test=1000):
        # we use the 'tweet_eval' dataset's sentiment split as a proxy (3-way)
        ds = load_dataset('tweet_eval', 'sentiment')
        if small:
            ds['train'] = ds['train'].shuffle(seed=42).select(range(min(small_train, len(ds['train']))))
            ds['test']  = ds['test'].shuffle(seed=42).select(range(min(small_test, len(ds['test']))))
        return ds

    def tokenize_batch(self, examples):
        # Expect text field 'text' for tweet_eval or 'text' for imdb
        text_key = 'text' if 'text' in examples else 'text'
        return self.tokenizer(examples['text'], truncation=True, padding='max_length', max_length=self.max_len)

    def to_torch(self, hf_dataset):
        # hf_dataset: a Dataset object with columns ['text', 'label']
        hf_dataset = hf_dataset.map(lambda examples: self.tokenizer(examples['text'], truncation=True, padding='max_length', max_length=self.max_len), batched=True)
        hf_dataset.set_format(type='torch', columns=['input_ids','attention_mask','label'])
        return hf_dataset
