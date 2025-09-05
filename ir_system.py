import faiss 
import numpy as np
import pickle
from datasets import load_dataset

def avg_precision(claim_id, top_k_abstract_ids): 
    match = 0 
    numerator = 0 
    for idx, abstract_id in enumerate(top_k_abstract_ids): 
        if abstract_id == claim_id: 
            match = match + 1 
            numerator = numerator + (match / (idx+1))
    if match == 0: 
        return 0
    return numerator / match 
    

claims_file = "/Users/kaavya/Documents/PhD/Classes/Self-Supervised/scripts/scifact_claim_embeddings.pkl"
abstracts_file = "/Users/kaavya/Documents/PhD/Classes/Self-Supervised/scripts/scifact_evidence_embeddings.pkl"

# Load the pickled embeddings from disk
with open(claims_file, "rb") as f:
    claim_embeddings = pickle.load(f)
claim_embeddings_list = list(claim_embeddings.values())


claims_dataset = load_dataset("allenai/scifact", "claims")
claims_gt = []
for item in claims_dataset['train']:

    claims_gt.append(
        (
            item['id'],  # "id"
            item['claim'],  # "abstract"
            item['cited_doc_ids']
        )
    )

#create a new claims {dict with the matching ids and embeddings 
full_claims_dict = {}
for item in claims_gt:

  #get the embedding
    embed = claim_embeddings[(item[0],item[1])]
    full_claims_dict[item[2][0]] = embed #TODO come back to this some claims have multiple evidence doc ids


# Load the pickled embeddings from disk
#abstract_embeddings is a dict
#keys are the document contents (which are actually a tuple of (doc_id, abstract), values are the embedding 
with open(abstracts_file, "rb") as f:
    abstract_embeddings = pickle.load(f) 
abstract_embeddings_list = list(abstract_embeddings.values()) #preserves the order
abstract_ids_list = []

#Sanity Check: get list of all the claims and see if there are overlaps 

claim_ids_list = list(full_claims_dict.keys())

for key in abstract_embeddings.keys():
    abs_id, abstract = key
    abstract_ids_list.append(abs_id)
abstract_ids_set = set(abstract_ids_list)
claim_ids_set = set(claim_ids_list)

overlap_set = claim_ids_set.intersection(abstract_ids_set)


#abstract_lut = {tuple(value): key for key, value in abstract_embeddings.items()} #key is the embedding, value is a tuple of the doc_id, abstract
abstract_lut = [] 
for (doc_id, abstract), embed in abstract_embeddings.items(): 
    abstract_lut.append((doc_id, abstract))

#Create the index store 
num_abstracts = len(abstract_embeddings.items())
dim = 1536 #got this by manually inspecting the length of the embedding
faiss_index = faiss.IndexFlatIP(dim) 

docs = np.asarray(abstract_embeddings_list, dtype=np.float32)
faiss_index.add(docs)


sum_of_aps = 0
sum_of_rrs = 0

#search the index store for the top-k docs for each claim 
for doc_id,embedding in full_claims_dict.items():
    distances, indexes = faiss_index.search(np.array([embedding], dtype=np.float32), k=50)


    #distances and indexes mats are q x k, q = number of query vectors and k = number of nearest neighbors 
    retrieved_abstract_ids = []
    reciprocal_rank = 0

    #extract a list of the matching abstract document id's
    for i, index in enumerate(indexes[0]):

        #indexes correspond to the faiss index, i is the order that I passed in 
        match_doc_id, match_abstract = abstract_lut[index]

        if match_doc_id == doc_id and reciprocal_rank == 0: 
                reciprocal_rank = 1/(i + 1)
        retrieved_abstract_ids.append(match_doc_id)
    
    sum_of_rrs = sum_of_rrs + reciprocal_rank
    sum_of_aps = sum_of_aps + avg_precision(doc_id, retrieved_abstract_ids)
    reciprocal_rank = 0 

MRR = sum_of_rrs / len(claim_embeddings.items())
MAP = sum_of_aps / len(claim_embeddings.items())
print(f"MAP for {len(claim_embeddings.items())} claims: {MAP}")
print(f"MRR for {len(claim_embeddings.items())} claims: {MRR}")
