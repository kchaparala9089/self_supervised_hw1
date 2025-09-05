import torch, torch._dynamo
torch._dynamo.disable()  
from transformers import AutoModelForSequenceClassification, AutoTokenizer, TrainingArguments, Trainer, ModernBertForSequenceClassification
from datasets import load_dataset, DatasetDict, Value
import evaluate
from torch.utils.data import DataLoader
from transformers import default_data_collator
from tqdm import tqdm
import numpy as np

def main():
    
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = load_dataset("wics/strategy-qa") 
    ds_full = ds['test']

    splits = ds_full.train_test_split(test_size=0.2, seed=42)

    train_ds = splits['train']

    temp = splits['test']
    splits = temp.train_test_split(test_size=0.5, seed=42)

    valid_ds = splits["train"]
    test_ds  = splits["test"]

    model_id = "answerdotai/ModernBERT-base" #"bert-base-uncased"

    # Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # Load the model
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2, attn_implementation="eager") #attaches classification head for 2 classes
    
    for mod in model.base_model.parameters(): #freeze everything except for the classifier head
       mod.requires_grad = False

    #model.classifier.weight.data.normal_(mean=0.0, std=1e-4)
    #model.classifier.bias.data.zero_()

    tokenizer.model_max_length = 512

    def preprocess_ds(sample): 
        txt = sample["question"]
        if sample['answer'] is None: 
            return
        dataset = tokenizer(txt, truncation=True, padding="max_length", max_length=512, return_token_type_ids=True)
        dataset["labels"] = int(sample["answer"])

        return dataset

    

    #filter out lines without an answer from the train and validation sets
    train_ds = train_ds.filter(lambda x: x["answer"] is not None)
    valid_ds = valid_ds.filter(lambda x: x["answer"] is not None)
    test_ds = test_ds.filter(lambda x: x["answer"] is not None)

    #print(f"length of train_ds:{len(train_ds)} length of valid_ds:{len(valid_ds)}, length of test_ds:{len(test_ds)}")

    train_ds = train_ds.map(preprocess_ds, batched=False)
    valid_ds = valid_ds.map(preprocess_ds, batched=False)
    test_ds = test_ds.map(preprocess_ds, batched=False)

    pp_ds = DatasetDict({
        'train':train_ds, 
        'val':valid_ds,
        'test':test_ds
    })


    metric = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        return metric.compute(predictions=preds, references=labels)

    args = TrainingArguments(
            output_dir="checkpoints",
            per_device_train_batch_size=16,
            gradient_accumulation_steps=2,
            per_device_eval_batch_size=16,
            learning_rate=1e-5,
            weight_decay=0.01,
            num_train_epochs=10,
            max_grad_norm = 1.0,
            eval_strategy="epoch",
            logging_strategy="epoch",
            save_strategy="epoch",
            warmup_ratio = 0.1
    )

    trainer = Trainer(
            model=model,
            args=args,
            train_dataset=pp_ds["train"],
            eval_dataset=pp_ds["val"],
            compute_metrics=compute_metrics,
    )
    trainer.train()

    

    return

if __name__ == "__main__":
    main()
