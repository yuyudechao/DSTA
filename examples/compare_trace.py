"""Pair expanded timing-path hops with the independent RF-arc diagnostics."""
import argparse
import gzip
import json
from pathlib import Path
import re


def aligned(raw, trace):
    norm=lambda name:name.replace(r'\[','[').replace(r'\]',']')
    samples={}
    pins={}
    for r in trace:
        if 'arc' in r:
            key=(norm(r['src']),r['from_rf'],norm(r['dst']),r['rf'])
            samples.setdefault(key,[]).append(r)
        elif 'pin' in r and 'slack' not in r:
            pins.setdefault((norm(r['pin']),r['rf']),[]).append(r)
    result={}
    for part in raw.split('DSTA_TRACE ')[1:]:
        h,body=part.split('\n',1)
        groups=[g for g in body.split('Startpoint:')[1:] if 'slack (' in g]
        group=min(groups,key=lambda g:float(re.search(r'([-\d.]+)\s+slack \(',g)[1]))
        mode='late' if h=='setup' else 'early'
        src=None
        rows=[]
        for line in group.splitlines():
            if 'data arrival time' in line:
                src=None
                mode='early' if h=='setup' else 'late'
            m=re.match(r'^\s*([\d.\- ]+?)\s+([\^v]) (\S+) \(',line)
            if not m: continue
            numbers=[float(v) for v in m[1].split()]
            if len(numbers)<3: continue
            dst=(m[3],int(m[2]=='v'))
            rr=dict(pin=dst[0],rf=dst[1],mode=mode,reference_delay=numbers[-2],
                    reference_slew=numbers[-3],reference_arrival=numbers[-1])
            if len(numbers)>=5: rr['reference_cap']=numbers[-4]
            if src and (arcs:=samples.get((*src,*dst))):
                # Keep alternatives (conditional arcs, domains, phases); never select by fit to the reference.
                rr['dsta_arcs']=[{k:a[k] for k in ('arc','clock','phase',mode+'_delay',mode+'_slew',mode+'_cap')} for a in arcs]
            if dst in pins:
                rr['dsta_pins']=[{k:a[k] for k in ('clock','phase',mode,mode+'_slew')} for a in pins[dst]]
            rows.append(rr)
            src=dst
        ref={label:float(m[1]) for label,pattern in {
            'slack':r'([-\d.]+)\s+slack \(', 'crpr':r'([-\d.]+)\s+[-\d.]+\s+clock reconvergence',
            'margin':r'([-\d.]+)\s+[-\d.]+\s+library (?:setup|hold) time',
            'required':r'([-\d.]+)\s+data required time','arrival':r'([-\d.]+)\s+data arrival time',
        }.items() if (m:=re.search(pattern,group))}
        # Required/corrected values in DSTA are local to the active clock phase.
        result[h]=dict(reference=ref,hops=rows,checks=[r for r in trace if r.get('check')==h and
                       any(norm(r['pin'])==x['pin'] and r['rf']==x['rf'] for x in rows)])
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    args=p.parse_args()
    for path in sorted(args.folder.glob('*.txt')):
        with gzip.open(path.with_suffix('.json.gz'),'rt') as f:
            result=aligned(path.read_text(),json.load(f))
        with gzip.open(path.with_suffix('.paired.json.gz'),'wt') as f:
            json.dump(result,f,separators=(',',':'))

if __name__=='__main__':
    main()
