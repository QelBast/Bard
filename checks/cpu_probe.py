"""Synthetic CPU latency probe. No MIDI or trained weights required."""
import json
import statistics
import time
import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention as attention

D, H, L = 384, 6, 8

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, D*3)
        self.out = nn.Linear(D, D)
        self.ff = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D*4), nn.GELU(), nn.Linear(D*4, D))

    def forward(self, x, cache=None, pos=0):
        n = x.size(0)
        q,k,v = self.qkv(self.norm(x)).view(n,3,H,D//H).permute(1,2,0,3).unbind()
        if cache is not None:
            cache[0,:,pos:pos+n] = k
            cache[1,:,pos:pos+n] = v
            k,v = cache[:,:,:pos+n].unbind()
        y = attention(q[None], k[None], v[None], is_causal=cache is not None and n>1 and pos==0)
        x = x + self.out(y.transpose(1,2).reshape(n,D))
        return x + self.ff(x)

@torch.inference_mode()
def main():
    torch.manual_seed(1)
    torch.set_num_threads(4)
    layers = nn.ModuleList(Block() for _ in range(L)).eval()
    head = nn.Linear(D,512)
    emb = nn.Embedding(512,D)
    print(torch.__version__, sum(p.numel() for m in (layers,head,emb) for p in m.parameters()),flush=True)

    for context, target in [(256,32),(256,128),(1024,128)]:
        ids = torch.randint(512,(context+target,))
        caches = [torch.empty(2,H,len(ids),D//H) for _ in layers]
        def run(rounds):
            tokens = ids.clone()
            if rounds < 0:
                # Causal prefix, then bidirectional target attending to cached prefix.
                x = emb(tokens[:context])
                for layer,cache in zip(layers,caches):
                    x = layer(x,cache,0)
                for _ in range(-rounds):
                    x = emb(tokens[context:])
                    for layer,cache in zip(layers,caches):
                        x = layer(x,cache,context)
                    tokens[context:] = head(x).argmax(-1)
            elif rounds:
                for _ in range(rounds):
                    x = emb(tokens)
                    for layer in layers:
                        x = layer(x)
                    tokens[context:] = head(x[context:]).argmax(-1)
            else:
                for i in range(target):
                    pos = 0 if i==0 else context+i-1
                    x = emb(tokens[pos:context+i])
                    for layer,cache in zip(layers,caches):
                        x = layer(x,cache,pos)
                    tokens[context+i] = head(x[-1]).argmax()
        for rounds in (0,4,8,-4,-8):
            run(rounds)
            times = []
            for _ in range(7):
                start = time.perf_counter()
                run(rounds)
                times.append(round((time.perf_counter()-start)*1000,2))
            row = dict(context=context,target=target,rounds=rounds,median_ms=statistics.median(times),samples_ms=times)
            print(json.dumps(row),flush=True)


if __name__ == "__main__":
    main()
