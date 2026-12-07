"""Native clock boundary sensitivities using sequential Liberty tables."""
from collections import defaultdict

import numpy as np

from .forward_sta import condition


def slope(table,x,y,axis):
    grid=table.x if axis==0 else table.y
    index=int(np.clip(np.searchsorted(grid,x if axis==0 else y,side='right')-1,0,len(grid)-2))
    a,b=grid[index:index+2]
    return ((table(b,y)-table(a,y)) if axis==0 else (table(x,b)-table(x,a)))/(b-a)


def extend_graph(rows, ends, levels, masters, pins, loads, tables, nonlinear=None, *, partials_needed=True):
    # A virtual source per Q preserves propagated launch latency. A virtual
    # sink per D represents the differential of the required-time check.
    # Both virtual edges have zero nominal delay and carry LUT partials.
    roles=defaultdict(list)
    for record in rows:
        role,mm,pin,rf,clk,crf,datum,slack=record
        roles[role,mm,int(pin),int(rf)].append((int(clk),int(crf),datum,float(slack)))
    edges={}
    descriptors={}
    for (role,mm,pin,rf),records in roles.items():
        m=int(mm=='min')
        sense=('rise','fall')[rf]
        # Use the clock/path tag of the worst check for this transition.
        clk,crf,datum,_=min(records,key=lambda r:r[3])
        timing_role=('setup','hold')[m] if role=='check' else 'Reg Clk to Q'
        groups=tables.get((masters[pin],pins[clk],pins[pin],timing_role),{})
        if not groups:
            continue
        gradients=np.zeros(4)
        if role=='check':
            x=loads[pin,3*m+1+rf]
            y=loads[clk,3*(1-m)+1+crf]
            matches=[g[sense+'_constraint'] for g in groups.values() if sense+'_constraint' in g
                     and abs(g[sense+'_constraint'](x,y)-float(datum))<.25]
            if len(matches)!=1:
                continue
            descriptors[role,pin,rf,m]=(role,matches[0],None,x,y)
            if partials_needed:gradients[0]=(1 if mm=='max' else -1)*slope(matches[0],x,y,0)
        else:
            possible={condition(r[2]) for r in records}
            if len(possible)!=1:
                continue
            group=groups.get(possible.pop(),{})
            if 'cell_'+sense not in group or sense+'_transition' not in group:
                continue
            x=loads[clk,3*m+1+crf]
            y=loads[pin,3*m]
            descriptors[role,pin,rf,m]=(role,group['cell_'+sense],group[sense+'_transition'],x,y)
            if partials_needed:gradients[1]=slope(group['cell_'+sense],x,y,1)
            if partials_needed:gradients[3]=slope(group[sense+'_transition'],x,y,1)
        edges.setdefault((role,pin,rf),np.zeros((2,4)))[m]=gradients
    slots={}
    source,destination,partials=[],[],[]
    extra_levels=[]
    for (role,pin,rf),grads in edges.items():
        if (role,pin) not in slots:
            slots[role,pin]=(len(levels)+len(extra_levels))//2
            extra_levels.extend([levels[2*pin]+(1 if role=='check' else -1)]*2)
        virtual=2*slots[role,pin]+rf
        real=2*pin+rf
        a,b=(real,virtual) if role=='check' else (virtual,real)
        if nonlinear is not None:
            for m in (0,1):
                detail=descriptors.get((role,pin,rf,m))
                if detail:
                    nonlinear[m].append((len(source),*detail))
        source.append(a)
        destination.append(b)
        partials.append(grads)
    # If only one transition has a derivative, the other keeps its native
    # anchor. Add a zero-partial identity for consistent endpoint deduplication.
    for (role,pin),slot in slots.items():
        for rf in (0,1):
            if (role,pin,rf) in edges: continue
            a,b=2*pin+rf,2*slot+rf
            a,b=(a,b) if role=='check' else (b,a)
            source.append(a)
            destination.append(b)
            partials.append(np.zeros((2,4)))
    mapped=[]
    for row in ends:
        row=list(row)
        for column,role in ((1,'check'),(4,'launch')):
            row[column]=str(slots.get((role,int(row[column])),int(row[column])))
        mapped.append(row)
    count={role:sum(k[0]==role for k in edges) for role in ('check','launch')}
    return (np.asarray(source,dtype=int),np.asarray(destination,dtype=int),np.r_[levels,extra_levels],
            np.asarray(partials).reshape(-1,2,4),mapped,count)
