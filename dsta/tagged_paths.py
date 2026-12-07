"""Tighten broad RF forecasts with bounded, native-compatible tag alternatives."""
import csv
import numpy as np


class TaggedPaths:
    def __init__(self,path,replay,mode,physical_nodes):
        g=replay.dag
        selected=[]
        pairs=set()
        with path.open() as f:
            for mm,slack,root,tag,capture,check,chain in csv.reader(f,delimiter='\t',quoting=csv.QUOTE_NONE):
                if mm!=mode: continue
                data=chain.split()
                nodes=list(map(int,data[::2]))
                times=np.array(data[1::2],float)
                selected.append((nodes,times,float(slack),(root,tag,capture,check)))
                pairs.update(zip(nodes,nodes[1:]))
        lookup={}
        sources={}
        targets={}
        for i,(a,b) in enumerate(zip(g.src,g.dst)):
            if (a,b) in pairs: lookup.setdefault((a,b),[]).append(i)
            if a>=physical_nodes and b<physical_nodes: sources[b]=i
            if b>=physical_nodes and a<physical_nodes: targets[a]=i
        self.edges=[];self.segment=[];self.begin=[];self.ep=[];self.slack=[];self.identity=[]
        slots={node:k for k,node in enumerate(replay.endpoints)}
        self.uncertain=0
        self.ambiguous=0
        roots=set()
        root_file=path.with_suffix('.tag_roots')
        if root_file.is_file():
            with root_file.open() as f:
                for mm,node,rf,arrival,tag in csv.reader(f,delimiter='\t',quoting=csv.QUOTE_NONE):
                    if mm==mode: roots.add((2*int(node)+(rf=='fall'),tag))
        observed_roots=set()
        for nodes,times,slack,ident in selected:
            final=g.dst[targets[nodes[-1]]] if nodes[-1] in targets else nodes[-1]
            if final not in slots: continue
            edges=[]
            for a,b,delta in zip(nodes,nodes[1:],np.diff(times)):
                poss=lookup.get((a,b),())
                if len(poss)!=1:
                    poss=[e for e in poss if abs(replay.delay[e]-delta)<.05]
                if not poss:break
                edges.append(poss)
            if len(edges)!=len(nodes)-1:
                self.uncertain+=1
                continue
            observed_roots.add((nodes[0],ident[0]))
            if nodes[0] in sources: edges.insert(0,[sources[nodes[0]]])
            if nodes[-1] in targets: edges.append([targets[nodes[-1]]])
            self.begin.append(len(self.segment))
            for group in edges:
                self.segment.append(len(self.edges))
                self.edges.extend(group)
                self.ambiguous+=int(len(group)>1)
            self.ep.append(slots[final]);self.slack.append(slack);self.identity.append(ident)
        self.edges=np.array(self.edges,np.int32)
        self.begin=np.array(self.begin,np.intp)
        self.segment=np.array(self.segment,np.intp)
        self.ep=np.array(self.ep,np.intp)
        self.slack=np.array(self.slack)
        self.sign=-1 if replay.late else 1
        self.stats=dict(native_alternatives=len(selected),represented=len(self.ep),
                        distinct_tags=len(set(self.identity)),endpoint_rf=len(set(self.ep)),
                        unresolved=self.uncertain,parallel_segments=self.ambiguous,
                        native_launch_roots=len(roots),path_launch_roots=len(observed_roots),
                        roots_in_census=len(roots & observed_roots))

    def tighten(self,slack,shifts):
        if len(self.begin):
            # Several conditional arcs can have the same native RF/delay.
            # Preserve the more harmful differential until native STA selects
            # the condition. Each endpoint is still charged once.
            worst=np.maximum.reduceat(shifts,self.segment) if self.sign<0 else np.minimum.reduceat(shifts,self.segment)
            path=self.slack+self.sign*np.add.reduceat(worst,self.begin)
            np.minimum.at(slack,self.ep,path)
        return slack
