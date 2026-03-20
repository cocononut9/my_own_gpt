import os, re
import pickle
import requests
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)

# hyperparameters
batch_size = 32 #一次并行训练多少条序列（B）
block_size = 128 #每条序列有多长、模型能看的上下文长度（T）
max_iters = 3000
eval_iters = 100
learning_rate = 3e-4
eval_interval = 200
n_embd = 256
n_head = 4
n_layer = 4
dropout = 0.2
vocab_size = 256

device = 'cuda' if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else 'cpu')
device = torch.device(device)
print("Using", device)

# get data
input_file_path = os.path.join(os.path.dirname(__file__), 'input_zhwiki.txt')
with open(input_file_path, 'r',encoding="utf-8") as f:
    data = f.read()
    data = re.sub(r"[^\u4e00-\u9fff0-9A-Za-z，。！？、；：“”‘’（）《》【】\s\.\,\-\:]", "", data)
    data = re.sub(r"\s+", " ", data)

def encode(s):
    return list(s.encode("utf-8")) 
def decode(ids):
    return bytes(ids).decode("utf-8", errors="ignore")

# could also use tiktoken
# tradeoff between sequence length and codebook size
arr = np.frombuffer(data.encode("utf-8"), dtype=np.uint8).astype(np.int64)
data = torch.from_numpy(arr)

# split train and test data
n = int(0.9 * len(data))
train_data = data[:n]
test_data = data[n:]

# define context and target
x = train_data[:block_size]
y = train_data[1:block_size+1]
for t in range(block_size):
    context = x[:t+1]
    target = y[t]

def get_batch(split):
    data = train_data if split == 'train' else test_data
    #从长文本里随机抽 batch_size 个起点 ix
    ix = torch.randint(len(data) - block_size, (batch_size,))
    #每个起点截取一段长度为 block_size 的输入 x
    x = torch.stack([data[i:i+block_size] for i in ix]) # (B, T)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]) # (B, T)
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval() 
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class MultiHead(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.head_size = head_size
        # self.key = nn.Linear(n_embd, head_size, bias=False)
        # self.query = nn.Linear(n_embd, head_size, bias=False)
        # self.value = nn.Linear(n_embd, head_size, bias=False)
        self.kqv = nn.Linear(n_embd, n_embd * 3, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size,block_size)))
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x):
        assert n_embd == n_head * self.head_size
        B, T, C = x.shape
        kqv = self.kqv(x).reshape((B, T, 3, n_head, self.head_size))
        k = torch.permute(kqv[:,:,0,:,:],(0,2,1,3))
        q = torch.permute(kqv[:,:,1,:,:],(0,2,1,3))
        v = torch.permute(kqv[:,:,2,:,:],(0,2,1,3)) # (B, n_head, T, head_size)
        # compute attention scores
        wei = q @ k.transpose(-2,-1) / torch.sqrt(torch.tensor(self.head_size, device=x.device, dtype=x.dtype))
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei,dim=-1) 
        wei = self.dropout(wei)# (B, n_head, T, T)
        # perform weighted aggregation of the values 
        out = wei @ v # 每个位置 i 的输出 out[:, i, :] 是对所有历史位置 j 的 value 向量按权重加权求和：
        out = torch.permute(out,(0,2,1,3)).reshape(B, T, n_embd)
        out = self.dropout(self.proj(out))
        return out

    
class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )
    def forward(self,x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHead(head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x
    
    

class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd,n_head) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        
    def forward(self,idx,targets=None):
        B,T = idx.shape
        tok_emb = self.token_embedding_table(idx) #(B,T,C)
        pos = torch.arange(T, device=idx.device)
        pos_emb = self.position_embedding_table(pos) # (T,C)
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x) #(B, T, vocab_size)

        if targets == None:
            loss = None
        else:
            B,T,C = logits.shape
            logits = logits.view(B*T,C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits,targets)
        return logits, loss
    
    def generate(self,idx,max_new_tokens):
        for _ in range(max_new_tokens):
            temperature = 0.8
            top_k = 50
            #crop idx to last block_size tokens
            idx_cond = idx[:,-block_size:]
            logits,loss = self(idx_cond)
            logits = logits[:,-1,:] / temperature

            v, ix = torch.topk(logits, top_k)
            mask = torch.full_like(logits, float('-inf'))
            mask.scatter_(1, ix, v)
            logits = mask

            probs = F.softmax(logits, dim=-1)
            idex_next = torch.multinomial(probs,num_samples=1)
            idx = torch.cat((idx,idex_next),dim=1)
        return idx
    


model = GPTLanguageModel(vocab_size)
m = model.to(device)

optimizer = torch.optim.AdamW(model.parameters(),lr=learning_rate)

for iter in range(max_iters):
    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb,yb = get_batch('train')

    logits, loss = model(xb,yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# generate from the model
m.eval()
prompt = "中国的历史可以追溯到"
context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
out = m.generate(context, max_new_tokens=300)
out_ids = out[0].tolist()         
print(decode(out_ids))            