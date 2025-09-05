import nltk
import numpy as np 
import math
import argparse
import torch
import random
from nltk.tokenize import word_tokenize
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline


def main(): 
    parser = argparse.ArgumentParser()
    parser.add_argument("--sampling", action="store_true")
    parser.add_argument("--perplexity", action="store_true")
    parser.add_argument("--shuffle_text", action="store_true")
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temp", type=float)

    args = parser.parse_args()


    def perplexity(text:str, change_order:bool) -> float:
        if change_order:
            #split on whitespaces
            text = text.split()
            #randomly shuffle the text
            random.shuffle(text)
            #join it all together again
            text = ' '.join(text) 

        tokens = tokenizer(text, return_tensors="pt") #tokenize the text
        input_ids = tokens.input_ids.to(device) # move the tokens to the device 

        #to calculate perplexity get the neg log-likelihood of the text and exponentiate it
        with torch.no_grad(): 
            loss = model(input_ids, labels=input_ids).loss #neg log-likelihood is the loss

        return math.exp(loss.item()), text #exponentiate to get the perplexity 

    def perplexity_analysis(shuffle): 
        text = "Soon she hears her mother's sniffles change to steady breathing, then to the softest of snores, which in the girl's mind seem to impose order on the scattered sounds of the night, from the wooden walls exhaling the day's heat to the scuffing sounds of the dog in the sandy courtyard outside. A brainfever bird calls out. She imagines the bird looking down at the clearning where the rectangular thatched roof squats over their house." #excerpt from Covenant of Water
        ppl, text = perplexity(text, shuffle)
        print(f"Text: {text}\n\nPerplexity: {ppl}\n")

        return
        
    def sampling_analysis(dev, do_sample=False, temperature=0):
        #PART B
        prompt = "Once upon a time "
        prompt_tokens = tokenizer(prompt, return_tensors="pt").to(dev)
        if do_sample:
            generated_tokens = model.generate(**prompt_tokens, max_new_tokens=500, do_sample=True, temperature=temperature) 
        else: 
            print("greedy decoding")
            generated_tokens = model.generate(**prompt_tokens, max_new_tokens=500, do_sample=False) #greedy decoding
        
        generated_text = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
        
        print(f"\ngenerated_text:{generated_text}")


    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "distilgpt2"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
    model.eval()

    if args.perplexity:
        perplexity_analysis(args.shuffle_text)
    if args.sampling: 
        if args.do_sample:
            sampling_analysis(device, args.do_sample, args.temp)
        else: #greedy decoding
            sampling_analysis(device)



if __name__ == "__main__": 

    main()