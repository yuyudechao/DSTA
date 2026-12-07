"""Liberty NLDM table parsing and bilinear interpolation."""
from functools import lru_cache
from bisect import bisect_right
import json
import re
import numpy as np
from .liberty_prune import compact
from .liberty_syntax import entries, attributes, read_liberty, unquote, boolean_key

MAX_CHECKS = {'setup', 'recovery'}
MIN_CHECKS = {'hold', 'removal'}
CHECKS = MAX_CHECKS | MIN_CHECKS


@lru_cache(maxsize=4096)
def condition(expr):
    return json.dumps(boolean_key(expr or None), sort_keys=True)


def numbers(value):
    return np.array([float(x) for x in re.findall(r'[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?', value)])


class Table:
    def __init__(self, x, y, values):
        self.x, self.y = np.asarray(x), np.asarray(y)
        self.values = np.asarray(values).reshape(len(x), len(y))
        if any(len(a) < 2 or np.any(np.diff(a) <= 0) for a in (self.x, self.y)):
            raise ValueError('Expected increasing 2D NLDM axes')

    def __call__(self, x, y):
        # OpenSTA extrapolates using the closest pair, rather than clamping.
        i = min(max(bisect_right(self.x, x) - 1, 0), len(self.x) - 2)
        j = min(max(bisect_right(self.y, y) - 1, 0), len(self.y) - 2)
        u = (x-self.x[i])/(self.x[i+1]-self.x[i])
        v = (y-self.y[j])/(self.y[j+1]-self.y[j])
        z = self.values
        return (1-u)*((1-v)*z[i,j]+v*z[i,j+1])+u*((1-v)*z[i+1,j]+v*z[i+1,j+1])


def load_tables(paths, selected_roles=None, *, selected_cells=None, pins=None, arc_types=None):
    result = {}
    for path in dict.fromkeys(paths):
        lib = next(v for k,v in entries(compact(read_liberty(path))) if k == 'library')
        parts = list(entries(lib.body))
        la = attributes(parts)
        units = {'1ps':1.,'1ns':1000.}
        cap_units = {'1,ff':1.,'1,pf':1000.}
        ts_unit = units[la['time_unit'].lower()]
        cap_unit = cap_units[dict(parts)['capacitive_load_unit'][1].replace(' ','').lower()]
        templates = {unquote(v.args): dict(entries(v.body)) for k,v in parts if k == 'lu_table_template'}
        types = {unquote(v.args):attributes(entries(v.body)) for k,v in parts if k=='type'}
        for k,cell in parts:
            if k != 'cell': continue
            name = unquote(cell.args)
            if selected_cells is not None and name not in selected_cells: continue
            for pk,pin in entries(cell.body):
                if pk not in ('pin','bus'): continue
                pin_items = list(entries(pin.body))
                pa = attributes(pin_items)
                pin_names = [unquote(pin.args)]
                if pk=='bus':
                    bt = types[pa['bus_type']]
                    lo,hi = sorted((int(bt['bit_from']),int(bt['bit_to'])))
                    pin_names = [f'{pin_names[0]}[{bit}]' for bit in range(lo,hi+1)]
                if pins is not None:
                    nominal = float(pa.get('capacitance',0.))
                    attrs = dict(pin_items)
                    hi,lo = [],[]
                    for rf in ('rise','fall'):
                        value = float(pa.get(rf+'_capacitance',nominal))
                        limits = attrs.get(rf+'_capacitance_range')
                        low,high = numbers(limits[1]) if limits else (value,value)
                        hi.append(float(high)-nominal)
                        lo.append(float(low)-nominal)
                    for pn in pin_names:
                        pins[name,pn] = pa['direction'],nominal*cap_unit,tuple(v*cap_unit for v in hi+lo)
                for tk,timing in pin_items:
                    if tk != 'timing': continue
                    ts = list(entries(timing.body)); a = attributes(ts)
                    typ = a.get('timing_type','combinational')
                    if typ not in ('combinational', 'combinational_rise', 'combinational_fall', 'rising_edge', 'falling_edge', 'setup_rising', 'setup_falling','recovery_rising','recovery_falling','hold_rising','hold_falling','removal_rising','removal_falling'): continue
                    role = next((r for r in CHECKS if typ.startswith(r+'_')), 'Reg Clk to Q' if typ.endswith('_edge') else 'combinational')
                    if selected_roles is not None and role not in selected_roles:continue
                    tabs = {}
                    for kind,tab in ts:
                        if kind not in ('cell_rise','cell_fall','rise_transition','fall_transition','rise_constraint','fall_constraint'): continue
                        t = dict(entries(tab.body)); template = templates[unquote(tab.args)]
                        expected = ('constrained_pin_transition','related_pin_transition') if role in CHECKS else ('input_net_transition','total_output_net_capacitance')
                        axes = [template['variable_1']]
                        if 'variable_2' in template: axes.append(template['variable_2'])
                        grid = [numbers(t.get(f'index_{i}',template.get(f'index_{i}'))[1]) *
                                (cap_unit if axis=='total_output_net_capacitance' else ts_unit)
                                for i,axis in enumerate(axes,1)]
                        z = (numbers(t['values'][1])*ts_unit).reshape(tuple(map(len,grid)))
                        if tuple(axes)==expected:
                            x,y = grid
                        elif tuple(axes)==expected[::-1]:
                            y,x = grid
                            z = z.T
                        elif axes==[expected[1]]:
                            x,y = np.array([0.,1.]),grid[0]
                            z = np.stack((z,z))
                        else:
                            raise ValueError(f'Unsupported LUT axes {axes}')
                        tabs[kind] = Table(x,y,z)
                    for pn in pin_names:
                        key = (name, a.get('related_pin'), pn,role,condition(a.get('when')))
                        if tabs:
                            if key in result: raise ValueError(f'Duplicate timing table key: {key}')
                            result[key] = tabs
                            if arc_types is not None:
                                arc_types[key] = typ, a.get("timing_sense", "non_unate")
    return result
