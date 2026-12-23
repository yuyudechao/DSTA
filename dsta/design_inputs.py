"""Independent input readers for flat, post-CTS ASAP7 designs (ps, fF, µm)."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
import re
import tkinter

from .forward_sta import load_tables


def section(text, name):
    block = re.search(rf'^{name}\s+(\d+)\s*;(.*?)^END {name}\b', text, re.M | re.S)
    if not block:
        raise ValueError(f'Missing DEF section {name}')
    records = re.findall(r'^\s*-\s+([^;]+);', block[2], re.M)
    if len(records) != int(block[1]):
        raise ValueError(f'Incomplete DEF section {name}')
    return records


def placed(row,units):
    m = re.search(r'\+\s+(?:PLACED|FIXED|COVER)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+(\w+)', row)
    if not m:
        raise ValueError(f'Unplaced component or port: {row[:60]}')
    return float(m[1])/units, float(m[2])/units, m[3]


def components(text):
    units = float(re.search(r'UNITS DISTANCE MICRONS (\d+)', text)[1])
    instances = {}
    for row in section(text,'COMPONENTS'):
        inst,master = row.split(None,2)[:2]
        instances[inst] = (master,*placed(row,units))
    return units,instances


def read_def(path):
    text = path.read_text()
    units,instances = components(text)
    ports,nets = connections(text,units)
    return instances,ports,nets


def connections(text,units):
    ports,nets = {},{}
    for row in section(text, 'PINS'):
        if re.search(r'\+ USE (POWER|GROUND)', row):
            continue
        ports[row.split()[0]] = (re.search(r'\+ DIRECTION (\w+)', row)[1], *placed(row,units)[:2])
    for row in section(text, 'NETS'):
        conn = row.split('+', 1)[0]
        name = conn.split()[0]
        nets[name] = (re.findall(r'\(\s*(\S+)\s+(\S+)\s*\)', conn), '+ USE CLOCK' in row)
    return ports,nets


def read_lefs(paths, *, average_centers=False):
    geometry = {}
    for path in paths:
        for name, body in re.findall(r'^MACRO (\S+)\s*(.*?)^END \1\s*$', path.read_text(), re.M | re.S):
            size = re.search(r'\bSIZE (\S+) BY (\S+) ;', body)
            for port, pin in re.findall(r'^\s*PIN (\S+)\s*(.*?)^\s*END \1\s*$', body, re.M | re.S):
                rects = [list(map(float, r.split())) for r in re.findall(r'\bRECT\s+([^;]+);', pin)]
                if rects:
                    x = (min(r[0] for r in rects)+max(r[2] for r in rects))/2
                    y = (min(r[1] for r in rects)+max(r[3] for r in rects))/2
                    if average_centers:
                        x = sum(r[0]+r[2] for r in rects)/(2*len(rects))
                        y = sum(r[1]+r[3] for r in rects)/(2*len(rects))
                    geometry[name, port] = (x, y, float(size[1]), float(size[2]))
    return geometry


def read_rc(path,platform=None,scene='TC', *, technology_lefs=(), min_routing_layer=1):
    script = path.read_text()
    scale = 1.
    if 'set rc_cap_scale' in script and 'source $rc_platform_file' in script:
        factors = re.search(r'^set rc_cap_scale \{([^}]+)\}',script,re.M)[1].split()
        scale = float(dict(zip(factors[::2],factors[1::2]))[scene.removesuffix('_test')])
        script = (platform/'util/setRC.tcl').read_text()
    rows = re.findall(r'^set_wire_rc -(signal|clock) -resistance (\S+) -capacitance (\S+)', script, re.M)
    result = {name:(float(r),float(c)*scale) for name,r,c in rows}
    # With scalar wire RC, placement estimation connects each physical pin
    # to the tree through the mean cut resistance in the lower routing stack.
    via = dict(re.findall(r'^set_layer_rc -via (\S+) -resistance (\S+)', script, re.M))
    if via:
        for lef in technology_lefs:
            layers = re.findall(r'^LAYER (\S+)\s+TYPE (\w+)\s*;', lef.read_text(), re.M)
            routes = [i for i, (_, kind) in enumerate(layers) if kind=='ROUTING']
            if len(routes)<2:
                continue
            if not 1 <= min_routing_layer <= len(routes):
                raise ValueError(f'Invalid minimum routing layer {min_routing_layer}')
            first, last = routes[min_routing_layer-1], routes[len(routes)//2-1]
            cuts = [float(via.get(name, 0.)) for name,kind in layers[first:last]
                    if kind=='CUT']
            result['pin_access'] = max(sum(cuts)/len(cuts) if cuts else 0.,1.e-6)
            break
    return result


def _one_library(path, cells):
    pins, types = {}, {}
    groups = load_tables([path], selected_cells=cells, pins=pins, arc_types=types)
    return pins, types, groups


def _merge_libraries(tasks,used):
    pins,types,tables = {},{},{}
    for task in tasks:
        p,t,g = task.result()
        p = {k:v for k,v in p.items() if k[0] in used}
        if pins.keys() & p.keys():
            raise ValueError('Multiple definitions of a master in one corner')
        pins.update(p)
        types.update((k,v) for k,v in t.items() if k[0] in used)
        tables.update((k,v) for k,v in g.items() if k[0] in used)
    return pins,types,tables


def read_libraries(paths,cells,workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return _merge_libraries([pool.submit(_one_library,p,cells) for p in paths],cells)


def warm_cuda(device):
    import torch
    # The driver creates its primary context on the first allocation.
    torch.empty(1,device=device)


def read_inputs(netlist,lefs,libs,workers,device):
    text = netlist.read_text()
    units,inst = components(text)
    candidates = {values[0] for values in inst.values()}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(_one_library,path,candidates) for path in libs]
        # Workers parse/decompress libraries while the host links DEF connections.
        if str(device).startswith('cuda'):
            warm_cuda(device)
        ports,nets = connections(text,units)
        geometry = read_lefs(lefs)
        used = {inst[n][0] for con,_ in nets.values() for n,_ in con if n!='PIN'}
        pins,types,tables = _merge_libraries(tasks,used)
    return inst,ports,nets,geometry,pins,types,tables


@dataclass
class Constraints:
    clock: str
    period: float
    input_arrival: float
    output_clock: float
    output_delay: float
    uncertainty: dict
    max_delays: dict
    domains: list = field(default_factory=list)
    false_from: tuple = ()
    false_to: tuple = ()
    no_input_hold: bool = False
    no_macro_hold: bool = False
    case_pins: tuple = ()
    case_ports: tuple = ()
    input_overrides: tuple = ()
    input_slew: float = 0.
    output_load: float = 0.
    gating_edges: tuple = ()
    waveforms: dict = field(default_factory=dict)
    output_overrides: tuple = ()


def read_sdc(path, platform=None):
    """Evaluate the supported post-CTS constraints in a safe Tcl interpreter."""
    tcl = tkinter.Tcl()
    tcl.call('interp', 'create', '-safe', 'sdc')
    events = defaultdict(list)
    def register(name, callback):
        tcl.createcommand('dsta_' + name, callback)
        tcl.call('interp', 'alias', 'sdc', name, '', 'dsta_' + name)
    # SDC scripts may print collection counts in a safe interpreter without stdout.
    register('puts',lambda message: '')
    def selection(*args):
        if len(args)==1 or (len(args)==2 and args[0]=='-quiet'):
            return args[-1]
        raise ValueError(f'Unsupported SDC selector {args}')
    for name in ('get_ports','get_clocks'):
        register(name,selection)
    def select(options):
        def callback(*args):
            if args not in options: raise ValueError(f'Unsupported SDC selector {args}')
            return options[args]
        return callback
    register('all_inputs',select({(): 'ALL_INPUTS', ('-no_clocks',): 'DATA_INPUTS'}))
    register('all_outputs',lambda:'OUTPUTS')
    register('all_clocks',lambda:'CLOCKS')
    register('all_registers',select({(): 'REGISTERS', ('-cells',): 'REG_CELLS'}))
    register('get_cells',select({('-hier','*'): 'CELLS', ('-quiet','-hier','-filter','ref_name =~ ht_asap7_*'): 'MACROS'}))
    def get_pins(*args):
        if args[-1]=='direction == input' and 'MACROS' in args: return '@macro_inputs'
        if args[:-1] in (('-quiet','-of_objects','REG_CELLS','-filter'),('-quiet','-of_objects','CELLS','-filter')) and args[-1].startswith('lib_pin_name == '):
            return ('@regpin/' if 'REG_CELLS' in args else '@pin/')+args[-1].split()[-1]
        raise ValueError(f'Unsupported pin selector {args}')
    register('get_pins',get_pins)
    register('current_design',lambda *args:args[0] if args else 'DESIGN')
    for name in ('group_path','set_max_fanout','set_max_delay','create_clock','set_clock_latency',
                 'set_input_delay','set_output_delay','set_clock_uncertainty','set_units','set_propagated_clock',
                 'set_clock_groups','set_clock_gating_check','set_input_transition','set_load','set_false_path','set_case_analysis'):
        register(name,lambda *args,name=name:events[name].append(args) or '')
    try:
        script = path.read_text()
        include = 'source [file join $::env(PLATFORM_DIR) util constraints.sdc]'
        if platform is not None and include in script:
            script = script.replace(include, (platform/'util/constraints.sdc').read_text())
        tcl.call('interp', 'eval', 'sdc', script)
    except tkinter.TclError as exc:
        raise ValueError(f'Unsupported or invalid SDC in {path}: {exc}') from exc
    # Native timing uses ps, fF and kOhm. OpenSTA set_units checks the library units.
    units={'-time':'ps','-capacitance':'fF','-resistance':'kOhm','-voltage':'V','-current':'mA','-power':'pW'}
    for args in events['set_units']:
        if len(args)%2 or any(units.get(k)!=v for k,v in zip(args[::2],args[1::2])):
            raise ValueError(f'Unsupported SDC units {args}, expected {units}')
    for args in events['set_clock_gating_check']:
        i=0
        while i<len(args):
            if args[i] in ('-rise','-fall'): i+=1
            elif args[i] in ('-setup','-hold') and i+1<len(args): float(args[i+1]); i+=2
            else: raise ValueError(f'Unsupported clock gating selector {args}')
        if not any(x in args for x in ('-setup','-hold')): raise ValueError(f'Missing gating margin {args}')
    clocks, real, falls = {}, [], {}
    for args in events['create_clock']:
        options = list(args)
        def consume(flag):
            i = options.index(flag)
            value = options[i+1]
            del options[i:i+2]
            return value
        name, period = consume('-name'), float(consume('-period'))
        falling=period/2
        if '-waveform' in options:
            waveform = list(map(float, tcl.splitlist(consume('-waveform'))))
            if len(waveform)!=2 or waveform[0]!=0 or not 0<waveform[1]<period:
                raise ValueError(f'Unsupported waveform: {waveform}')
            falling=waveform[1]
        if len(options)>1 or period<=0:
            raise ValueError(f'Unsupported clock definition: {args}')
        clocks[name] = period
        if options:
            real=[c for c in real if c[0]!=name and c[1]!=options[0]]
            real.append((name,options[0],period))
            falls[options[0]]=falling
    if not real:
        raise ValueError('Missing physical clock')
    async_groups = []
    for args in events['set_clock_groups']:
        options = iter(args)
        groups = []
        is_async = False
        for token in options:
            if token == '-asynchronous':
                is_async = True
            elif token == '-name':
                if next(options, None) is None: raise ValueError(f'Missing clock group name {args}')
            elif token == '-group':
                names = set(tcl.splitlist(next(options, '')))
                if not names or not names.issubset(clocks): raise ValueError(f'Unknown clock group {args}')
                groups.append(names)
            else:
                raise ValueError(f'Unsupported clock groups option {token}')
        if not is_async or len(groups)<2: raise ValueError(f'Unsupported clock groups {args}')
        async_groups.append(groups)
    def asynchronous(a,b):
        return any(any(a in x and b in y and x!=y for x in groups for y in groups) for groups in async_groups)
    if any(not asynchronous(a,b) for i,(a,_,_) in enumerate(real) for b,_,_ in real[:i]):
        raise ValueError('Distinct physical clocks must be declared asynchronous')
    latency = {clock:float(v) for v,clock in events['set_clock_latency']}
    overrides,output_overrides = [],[]
    def io_delay(name,target):
        rows = events[name]
        base = [r for r in rows if r[-1]==target]
        if len(base)!=1 or base[0][1]!='-clock': raise ValueError(f'Unsupported {name}: {rows}')
        v,_,clock,_ = base[0]
        if clock not in clocks: raise ValueError(f'Unknown IO clock {clock}')
        for value,flag,clk,ports in rows:
            if ports!=target:
                if flag!='-clock' or clk not in clocks or asynchronous(clk,clock):
                    raise ValueError(f'Unsupported IO clock association {clk} on {ports}')
                if name=='set_input_delay': overrides.append((ports,float(value)+latency.get(clk,0.)))
                else: output_overrides.append((ports,latency.get(clk,0.)-float(value)))
        return float(v),latency.get(clock,0.)
    max_delays = {}
    for args in events['set_max_delay']:
        ignore = args[0]=='-ignore_clock_latency'
        value, fr, source, to, sink = args[int(ignore):]
        key = (source, sink)
        supported = {('DATA_INPUTS','REGISTERS'):True, ('REGISTERS','OUTPUTS'):True,
                     ('DATA_INPUTS','OUTPUTS'):False}
        if fr!='-from' or to!='-to' or supported.get(key)!=ignore:
            raise ValueError(f'Unsupported path constraint: {args}')
        max_delays[key] = float(value)
    if max_delays:
        if len(max_delays)!=3 or events['set_input_delay'] or events['set_output_delay']:
            raise ValueError('Expected the three macro path budgets without virtual-clock I/O delays')
        inp = ilat = olat = out = 0.
    else:
        inp, ilat = io_delay('set_input_delay','DATA_INPUTS')
        out, olat = io_delay('set_output_delay','OUTPUTS')
    unc = {'setup':0.,'hold':0.}
    for check, value, group in events['set_clock_uncertainty']:
        if (group!='CLOCKS' and (len(real)!=1 or group!=real[0][0])) or check not in ('-setup','-hold'):
            raise ValueError('Unsupported clock uncertainty selector')
        unc[check[1:]] = float(value)
    false_from,false_to,case_ports,case_pins=[],[],[],[]
    no_input_hold = no_macro_hold = False
    for args in events['set_false_path']:
        if args==('-hold','-from','DATA_INPUTS'): no_input_hold=True
        elif args==('-hold','-to','@macro_inputs'): no_macro_hold=True
        elif len(args)==2 and args[0] in ('-to','-from'):
            target=args[1]
            if (target.startswith('@') and (args[0]!='-to' or not target.startswith(('@pin/','@regpin/')))) or any(x in target for x in ('*','?',' ')):
                raise ValueError(f'Unsupported exception scope {args}')
            (false_from if args[0]=='-from' else false_to).append(args[1])
        else: raise ValueError(f'Unsupported exception {args}')
    for value,sel in events['set_case_analysis']:
        if value not in ('0','1'): raise ValueError(f'Unsupported case value {value}')
        if sel.startswith('@') and not sel.startswith('@pin/') or any(c in sel for c in '*? '):
            raise ValueError(f'Unsupported case selector {sel}')
        if sel.startswith('@pin/'):
            case_pins.append((sel[len('@pin/'):],int(value)))
        else:
            case_ports.append((sel,int(value)))
    io_clock = events['set_input_delay'][0][2] if events['set_input_delay'] else real[0][0]
    io_clocks=[r[2] for cmd in ('set_input_delay','set_output_delay') for r in events[cmd]]
    if any(asynchronous(clk,io_clock) for clk in io_clocks):
        raise ValueError('Independent IO clocks require per-domain input/output budgets')
    domains = [(port,period,not asynchronous(name,io_clock)) for name,port,period in real]
    def boundary(name,selector):
        if not events[name]:return 0.
        v,sel = events[name][0]
        if len(events[name])!=1 or sel!=selector:raise ValueError(f'Unsupported {name}')
        return float(v)
    return Constraints(real[0][1],real[0][2],inp+ilat,olat,out,unc,max_delays,domains,
                       tuple(false_from),tuple(false_to),no_input_hold,no_macro_hold,tuple(case_pins),tuple(case_ports),
                       tuple(overrides),boundary('set_input_transition','ALL_INPUTS'),boundary('set_load','OUTPUTS'),
                       tuple(events['set_clock_gating_check']), falls,tuple(output_overrides))
