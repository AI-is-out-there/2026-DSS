import argparse
from pathlib import Path
import copy, random
import numpy as np,pandas as pd,networkx as nx,torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,f1_score,recall_score,precision_score,confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
torch.set_num_threads(1)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / 'outputs'
def generate(seed):
 r=np.random.default_rng(seed); n=240;centers=np.repeat(np.arange(8),30)
 G=nx.stochastic_block_model([30]*8,[[.20 if a==b else .006 for b in range(8)] for a in range(8)],seed=seed)
 for c in range(8):
  for a in range(c*30,(c+1)*30-1):G.add_edge(a,a+1)
 c=r.uniform(-1,1,8)[centers];noise=lambda s:r.normal(0,s,n)
 x1=np.clip(.84-.10*c+noise(.18),0,1);x2=np.clip(.45+.19*c+noise(.20),0,1);x3=np.clip(.27+.11*c+noise(.18),0,1);x4=np.clip(.48+.26*c+noise(.23),0,1);x5=np.clip(r.beta(2,3,n)+noise(.11),0,1);x6=np.clip(r.uniform(.06,.95,n)+noise(.04),0,1)
 X=np.stack([x1,x2,x3,x4,x5,x6],1).astype('float32');A=nx.to_numpy_array(G,nodelist=range(n),dtype=np.float32)
 score=.48*(1-x1)+.42*x2+.28*x3+.20*x4+.14*x5+.33*(A@x2)/np.maximum(A.sum(1),1)+.25*c+r.normal(0,.080,n);y=(score>np.median(score)).astype('int64')
 return G,A,X,y,centers

def norm(A):
 B=A+np.eye(len(A),dtype=np.float32);d=1/np.sqrt(B.sum(1));return torch.tensor(d[:,None]*B*d[None,:])
class MLP(nn.Module):
 def __init__(self,n):super().__init__();self.l1=nn.Linear(n,24);self.l2=nn.Linear(24,2)
 def forward(self,x,a):return self.l2(F.dropout(F.relu(self.l1(x)),.2,training=self.training))
class GCN(nn.Module):
 def __init__(self,n):super().__init__();self.l1=nn.Linear(n,24,bias=False);self.l2=nn.Linear(24,2)
 def forward(self,x,a):return self.l2(a@F.dropout(F.relu(self.l1(a@x)),.2,training=self.training))
class SAGE(nn.Module):
 def __init__(self,n):super().__init__();self.l1=nn.Linear(n*2,24);self.l2=nn.Linear(48,2)
 def forward(self,x,a):
  h=F.dropout(F.relu(self.l1(torch.cat([x,a@x],-1))),.2,training=self.training);return self.l2(torch.cat([h,a@h],-1))
class GAT(nn.Module):
 def __init__(self,n):
  super().__init__();self.w1=nn.Linear(n,16,bias=False);self.w2=nn.Linear(16,2,bias=False);self.s1=nn.Parameter(torch.empty(16));self.d1=nn.Parameter(torch.empty(16));self.s2=nn.Parameter(torch.empty(2));self.d2=nn.Parameter(torch.empty(2))
  for p in [self.s1,self.d1,self.s2,self.d2]:nn.init.xavier_uniform_(p.unsqueeze(0))
 def agg(self,h,a,s,d):
  e=F.leaky_relu((h*s).sum(-1)[:,None]+(h*d).sum(-1)[None,:],.2).masked_fill(a<=0,-1e9);return F.dropout(F.softmax(e,1),.15,training=self.training)@h
 def forward(self,x,a):return self.agg(self.w2(F.dropout(F.elu(self.agg(self.w1(x),a,self.s1,self.d1)),.2,training=self.training)),a,self.s2,self.d2)
def run(cls,x,y,a,ids,seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);m=cls(6);opt=torch.optim.Adam(m.parameters(),lr=.018,weight_decay=.004);tr,va,te=ids;bf=-1;bl=float('inf');wait=0
 for epoch in range(1,171):
  m.train();opt.zero_grad();o=m(x,a);F.cross_entropy(o[tr],y[tr]).backward();opt.step();m.eval()
  with torch.no_grad():
   o=m(x,a);f=f1_score(y[va],o[va].argmax(1),average='macro',zero_division=0);l=F.cross_entropy(o[va],y[va]).item()
  if f>bf+1e-7 or (abs(f-bf)<1e-7 and l<bl-1e-6):bf,bl,best,bep,wait=f,l,copy.deepcopy(m.state_dict()),epoch,0
  else:wait+=1
  if wait>=35:break
 m.load_state_dict(best);m.eval()
 with torch.no_grad():pred=m(x,a)[te].argmax(1).numpy()
 yy=y[te].numpy();tn,fp,fn,tp=confusion_matrix(yy,pred,labels=[0,1]).ravel()
 return dict(accuracy=accuracy_score(yy,pred),macro_f1=f1_score(yy,pred,average='macro'),recall=recall_score(yy,pred,zero_division=0),precision=precision_score(yy,pred,zero_division=0),tn=tn,fp=fp,fn=fn,tp=tp,best_epoch=bep)
def prepare_split(features, labels, split_seed):
 indices = np.arange(len(labels))
 train, rest = train_test_split(indices, test_size=.4, stratify=labels, random_state=split_seed)
 validation, test = train_test_split(rest, test_size=.5, stratify=labels[rest], random_state=split_seed)
 scaler = StandardScaler().fit(features[train])
 return torch.tensor(scaler.transform(features)), (train, validation, test)

def graph_controls(graph, adjacency, graph_seed, split_seed):
 rewired = graph.copy()
 edges = graph.number_of_edges()
 nx.double_edge_swap(rewired, nswap=10 * edges, max_tries=100 * edges, seed=graph_seed * 100 + split_seed)
 shuffled = nx.to_numpy_array(rewired, nodelist=range(len(adjacency)), dtype=np.float32)
 if not np.array_equal(adjacency.sum(1), shuffled.sum(1)):
  raise ValueError('Edge swaps changed the degree sequence')
 return norm(adjacency), norm(np.zeros_like(adjacency)), norm(shuffled)

def main(output=DEFAULT_OUTPUT):
 output.mkdir(parents=True, exist_ok=True)
 rows=[];graphs=[]
 for gs in range(2026,2031):
  G,A,X,y,c=generate(gs);graphs.append(dict(graph_seed=gs,nodes=240,edges=G.number_of_edges(),connected=nx.is_connected(G),class0=int((y==0).sum()),class1=int((y==1).sum())))
  if gs==2026:
   pos=nx.spring_layout(G,seed=10,k=.2,iterations=70);fig,ax=plt.subplots(figsize=(8,5));nx.draw_networkx_edges(G,pos,alpha=.18,width=.6,ax=ax);nx.draw_networkx_nodes(G,pos,node_size=30,node_color=c,cmap='tab10',ax=ax);ax.axis('off');fig.tight_layout();fig.savefig(output/'graph.png',dpi=200,bbox_inches='tight');plt.close(fig)
  for sp,seed in zip([42,43,44],[101,138,175]):
   x, ids = prepare_split(X, y, sp)
   yt = torch.tensor(y)
   original, no_edges, rewired = graph_controls(G, A, gs, sp)
   for name,cls,a in [('MLP',MLP,None),('GCN',GCN,original),('GCN-no-edges',GCN,no_edges),('GCN-rewired',GCN,rewired),('GraphSAGE',SAGE,torch.tensor(A/np.maximum(A.sum(1),1e-9)[:,None])),('GAT',GAT,torch.tensor(A+np.eye(240,dtype=np.float32)))]:
    rows.append(dict(graph_seed=gs,split_seed=sp,init_seed=seed,model=name,**run(cls,x,yt,a,ids,seed)))
   print(gs,sp,flush=True)
 df=pd.DataFrame(rows);df.to_csv(output/'results.csv',index=False);pd.DataFrame(graphs).to_csv(output/'graphs.csv',index=False)
 p=df.pivot(index=['graph_seed','split_seed'],columns='model',values='macro_f1');p['delta_no_edges']=p.GCN-p['GCN-no-edges'];p['delta_rewired']=p.GCN-p['GCN-rewired'];p.to_csv(output/'paired.csv')
 print(df.groupby('model')[['accuracy','macro_f1','recall','precision']].agg(['mean','std']).round(4));print(p[['delta_no_edges','delta_rewired']].describe());print(p.groupby(level=0)[['delta_no_edges','delta_rewired']].mean())
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11});names=['MLP','GCN-no-edges','GCN-rewired','GCN','GraphSAGE','GAT'];labels=['MLP','GCN без рёбер','GCN перемеш.','GCN исходная','GraphSAGE','GAT'];s=df.groupby('model').macro_f1.agg(['mean','std']).loc[names]*100
 fig,ax=plt.subplots(figsize=(8,4));ax.barh(labels,s['mean'],xerr=s['std'],color=['#bbbbbb']*3+['#555555']*3,capsize=4);ax.set_xlim(0,100);ax.set_xlabel('Macro-F1, % (среднее ± SD)');ax.invert_yaxis();ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(output/'metrics.png',dpi=200);plt.close(fig)
 pg=p.groupby(level=0)[['delta_no_edges','delta_rewired']].mean()*100;xx=np.arange(len(pg));fig,ax=plt.subplots(figsize=(8,3.8));ax.bar(xx-.18,pg.delta_no_edges,.36,label='Исходный − без рёбер',color='#444444');ax.bar(xx+.18,pg.delta_rewired,.36,label='Исходный − перемешанный',color='#aaaaaa');ax.axhline(0,color='black',lw=.8);ax.set_xticks(xx,pg.index);ax.set_ylabel('Разница macro-F1, п. п.');ax.set_xlabel('Seed генерации графа');ax.legend(fontsize=9);fig.tight_layout();fig.savefig(output/'paired.png',dpi=200);plt.close(fig)
if __name__ == '__main__':
 parser = argparse.ArgumentParser(description='Run all 90 colloquium trainings.')
 parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT, help='Directory for CSV and PNG results')
 main(parser.parse_args().output)
