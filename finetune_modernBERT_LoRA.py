import torch, torch._dynamo
torch._dynamo.disable()  
from transformers import AutoModelForSequenceClassification, AutoModel,AutoTokenizer, TrainingArguments, Trainer, ModernBertForSequenceClassification
from datasets import load_dataset, DatasetDict, Value
import evaluate
from peft import LoraConfig, get_peft_model, TaskType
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


    #print(model)
    lora_config = LoraConfig(
    task_type      = TaskType.SEQ_CLS,      # sequence classification
    r              = 1,                     # rank – try 4/8 first
    lora_alpha     = 1,                    # scaling
    lora_dropout   = 0.0,
    target_modules = "model.layers.20.attn.Wo",#["Wqkv", "Wo", "Wi"],    # names inside ModernBERT’s attention layers
    bias           = "none"                 # only train LoRA, not bias
    )
    model = get_peft_model(model, lora_config)

    model.classifier.weight.requires_grad = False

    # for p in model.model.parameters():      # freeze everything
    #     p.requires_grad = False

    model.print_trainable_parameters()

    #for mod in model.base_model.parameters(): #freeze everything except for the classifier head
    #    mod.requires_grad = False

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

    # pp_ds = pp_ds.cast_column("labels", Value("int64"))
    # pp_ds.set_format("torch") #convert the dataset to use tensors instead of numpy arrays

    # # ------------------------------------------------------------------
    # #  DEBUG: run one forward pass manually and inspect the tensors
    # # ------------------------------------------------------------------
    # required_cols = {"input_ids", "attention_mask", "token_type_ids", "labels"}

    # debug_ds = pp_ds["train"].remove_columns(
    #           [c for c in pp_ds["train"].column_names if c not in required_cols]
    #       )
    # dl = DataLoader(
    #         debug_ds,
    #         batch_size=8,
    #         shuffle=False,
    #         collate_fn=default_data_collator         # groups examples the same way Trainer will
    # )

    # batch = next(iter(dl))                          # first mini-batch
    # batch = {k: v.to(model.device) for k, v in batch.items()}

    # with torch.no_grad():
    #     out = model(**batch)

    # print("----- manual forward pass ----------------------------------")
    # print("loss value           :", out.loss)
    # print("logits contain NaN   :", torch.isnan(out.logits).any().item())
    # print("logits contain Inf   :", torch.isinf(out.logits).any().item())
    # print("labels min / max     :", batch["labels"].min().item(),
    #                             batch["labels"].max().item())
    # print("-------------------------------------------------------------")
    

    # required_cols = {"input_ids", "attention_mask", "token_type_ids", "labels"}
    # debug_val = pp_ds["val"].remove_columns(
    #             [c for c in pp_ds["val"].column_names if c not in required_cols]
    # )

    # val_loader = DataLoader(
    #         debug_val, batch_size=32, shuffle=False,
    #         collate_fn=default_data_collator)

    # for idx, batch in enumerate(tqdm(val_loader, desc="scan val")):
    #     batch = {k: v.to(model.device) for k, v in batch.items()}
    #     with torch.no_grad():
    #         out = model(**batch)
    #     if torch.isnan(out.loss):
    #         print(f"NaN loss in validation batch #{idx}")
    #         print("  logits contain NaN:", torch.isnan(out.logits).any().item())
    #         print("  logits contain Inf:", torch.isinf(out.logits).any().item())
    #         print("  labels unique     :", batch['labels'].unique())
    #         break
    # else:
    #     print("Every batch has a finite loss ➜ NaN arises later")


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
