import torch 
import sys 
import random
import argparse
import psutil, os
import time
import torch.nn as nn 
import numpy as np
from memory_profiler import memory_usage
import nltk
#nltk.download('punkt')
#nltk.download('punkt_tab')
from nltk.tokenize import word_tokenize

import torch.nn.functional as F
from calflops import calculate_flops
import matplotlib.pyplot as plt


class SelfAttention(nn.Module):
    def __init__(self): # embeddings are all in 10 dimensions
        super().__init__()
        self.Wq = nn.Linear(10,2, bias = False) #project to 2 dimensions
        self.Wv = nn.Linear(10,2, bias = False)
        self.Wk = nn.Linear(10,2, bias = False)
    def get_embeddings(self,x, device): 
        return torch.rand(10, device=device) #dummy embeddign
        # #one_hot_embedding = torch.zeros(10, device=device)
        # one_hot_embedding[x] = 1
        # return one_hot_embedding
    def forward(self, x):
        dev = x.device
        #get the embedding vectors for each position
        x_vecs = torch.stack([self.get_embeddings(w,dev) for w in x[0]], dim = 0)
        
        #calculate q, k , v for each element of x
        Q_mat = self.Wq(x_vecs)
        K_mat = self.Wv(x_vecs)
        V_mat = self.Wk(x_vecs)
        #pairwise similarity matrix between query and keys
        pairwise_sim_mat = torch.matmul(Q_mat,torch.transpose(K_mat, 0, 1))#each row is the vector of pairwise similarity scores for a position of the input
        #divide everything by sqrt of the embedding dimension
        d = x_vecs.shape[1]
        pairwise_sim_mat = pairwise_sim_mat / np.sqrt(d)
        #take the softmax across each row 
        softmax = F.softmax(pairwise_sim_mat, dim=1)
        #take the weighted sum of the value vectors 
        output_vecs = torch.matmul(softmax, V_mat)


def report_mean_and_str(data):
    mean  = np.mean(data)
    stdev = np.std(data, ddof=1) 
    return stdev,mean

def main(): 
    parser = argparse.ArgumentParser()
    parser.add_argument("--device_type", type=str, required=True)


    args = parser.parse_args()

    num_samples = 100
    input_lengths = [10, 100, 1000, 10000]

    flops_std = []
    flops_mean = []
    mem_std = []
    mem_mean = []
    wall_clk_std = []
    wall_clk_mean = []

    for input_length in input_lengths:

        flops_list = []
        mem_usage_list = [] 
        wall_clk_list = []
        for i in range(num_samples): 
            input_arg = [random.randint(0, 9) for _ in range(input_length)]
            

            if args.device_type == "gpu":
                device = torch.device('cuda')          # or torch.device('cuda:0')
                model  = SelfAttention().to(device)    # move model to GPU
                input_tensor = torch.tensor(
                        input_arg, dtype=torch.long, device=device
                ).unsqueeze(0)  


                flops, macs, params = calculate_flops(
                    model,
                    input_shape=(len(input_arg),1)   # or input_data=(dummy,)
                )
                flops_list.append(flops)

                #calculate memory consumption
                torch.cuda.reset_peak_memory_stats()
                model(input_tensor)
                mem_usage_list.append(torch.cuda.max_memory_allocated() / 1e6) #MB

                #calculate wall clock time
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                model(input_tensor)
                torch.cuda.synchronize()
                wall_clk_list.append(time.perf_counter() - t0) #seconds


            else:
                #define model and the input tensor 

                model = SelfAttention()
                input_tensor = torch.tensor(input_arg, dtype=torch.long).unsqueeze(0) 
                #wall clock time -- cpu 
                t0 = time.perf_counter()
                model(input_tensor)
                elapsed = time.perf_counter() - t0
                wall_clk_list.append(elapsed)



                flops, macs, params = calculate_flops(
                    model,
                    input_shape=(len(input_arg), 1),   # or input_data=(dummy,)
                )
                flops_list.append(flops)

                #calculate memory consumption
                def f():
                    output = model(input_tensor)
                    return output

                peak = memory_usage(f, max_usage=True, retval=False)   # MB
                mem_usage_list.append(peak)
            
        std,mean = report_mean_and_str(flops_list)
        flops_std.append(std)
        flops_mean.append(mean)
        std,mean = report_mean_and_str(mem_usage_list)
        mem_std.append(std)
        mem_mean.append(mean)
        std,mean = report_mean_and_str(wall_clk_list)
        wall_clk_std.append(std)
        wall_clk_mean.append(mean)


    plt.errorbar(input_lengths, flops_mean, yerr=flops_std, fmt='-o')
    plt.xlabel('input length')
    plt.ylabel('FLOPs')
    plt.savefig('flops_vs_inlength.png', dpi=300)

    plt.errorbar(input_lengths, mem_mean, yerr=mem_std, fmt='-o')
    plt.xlabel('input length')
    plt.ylabel('Memory Consumption (MB)')
    plt.savefig('mem_vs_inlength.png', dpi=300)      

    plt.errorbar(input_lengths, wall_clk_mean, yerr=wall_clk_std, fmt='-o')
    plt.xlabel('input length')
    plt.ylabel('Wall Clock Time (s)')
    plt.savefig('wallclk_vs_inlength.png', dpi=300)  

if __name__ == "__main__": 

    main()
