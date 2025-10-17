import ollama
### Checking llama3 is working
response = ollama.chat(model='saiga_llama3_8b:latest', messages=[
  {
    'role': 'user',
    'content': 'what is gcp?',
  },
])
print(response['message']['content'])

### checking gemma2 is working
response = ollama.chat(model='saiga_llama3_8b:latest', messages=[
  {
    'role': 'user',
    'content': 'what is gcp?',
  },
])
print(response['message']['content'])

from langchain_community.chat_models import ChatOllama
from ragas import evaluate
from langchain_community.embeddings import OllamaEmbeddings

llm_llama3 = ChatOllama(model="saiga_llama3_8b:latest",verbose=False,timeout=600,num_ctx=8192,disable_streaming=False)
             #base_url = 'http://localhost:11434')
embeddings_llama3 = OllamaEmbeddings(model="saiga_llama3_8b:latest")

#llm_llama3.invoke("Why is the sky blue?")

import torch
from ragas.metrics import (
    answer_relevancy,
    answer_correctness,
    faithfulness,
    context_recall,
    context_precision,
)
from ragas.run_config import RunConfig
import pandas as pd
from datasets import load_dataset
# loading the V2 dataset
amnesty_qa = load_dataset("explodinggradients/amnesty_qa", "english_v2")
amnesty_qa

### Selecting the 2 rows of dataset
eval_dataset = amnesty_qa["eval"].select(range(1,3))
eval_dataset.to_pandas()

### Clear the gpu memory
import gc
torch.cuda.empty_cache()
gc.collect()

result = evaluate(
    eval_dataset,
    metrics=[
        context_precision,
        faithfulness,
        answer_relevancy,
        context_recall,
    ],
    llm=llm_llama3,
    embeddings=embeddings_llama3,
    run_config =RunConfig(timeout=600, max_retries=20, max_wait=50,log_tenacity=False),
    raise_exceptions=True
)

df=result.to_pandas()
print(df.to_string(index=False))
