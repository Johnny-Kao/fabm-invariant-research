"""Native FABM contract screening; never equate harness success with defect confirmation."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import pyfabm
import yaml

ENV={"longitude":-4.15,"latitude":50.25,"number_of_days_since_start_of_the_year":0.,
     "temperature":10.,"wind_speed":1.,"surface_downwelling_shortwave_flux":50.,
     "downwelling_photosynthetic_radiative_flux":25.,
     "surface_downwelling_photosynthetic_radiative_flux":50.,
     "practical_salinity":35.,"pressure":10.,"density":1035.,
     "mole_fraction_of_carbon_dioxide_in_air":280.,"absorption_of_silt":.07,
     "mass_concentration_of_silt":1750.,"bottom_stress":0.,"cell_thickness":1.}

def load(path):
    return yaml.safe_load(path.read_text().replace("\t","  "))

def model(data,folder,label,shape=(),thickness=1.):
    p=folder/(label+".yaml")
    p.write_text(yaml.safe_dump(data,sort_keys=False))
    m=pyfabm.Model(str(p),shape=shape)
    for dep in m.dependencies:
        if dep.name=="cell_thickness": dep.value=thickness
        elif dep.name in ENV: dep.value=ENV[dep.name]
    missing=[d.name for d in m.dependencies if d.required and d.value is None]
    if missing: raise RuntimeError("Missing dependencies: "+str(missing))
    m.setCellThickness(thickness)
    if not m.start(): raise RuntimeError("Model start failed")
    return m

def sources(m,t=0.):
    a,b,c=m.get_sources(t=t)
    variables=[*m.interior_state_variables,*m.surface_state_variables,*m.bottom_state_variables]
    values=[*a,*b,*c]
    if len(variables)!=len(values): raise RuntimeError("state/rate count mismatch")
    return {v.name:np.array(x,dtype=float,copy=True) for v,x in zip(variables,values)}

def error(actual,expected):
    a,b=np.asarray(actual),np.asarray(expected)
    if a.shape!=b.shape: return {"error":"shape mismatch","actual_shape":list(a.shape),"expected_shape":list(b.shape)}
    if not np.isfinite(a).all() or not np.isfinite(b).all(): return {"error":"nonfinite"}
    return {"max_abs":float(np.max(np.abs(a-b),initial=0.)),
            "max_relative":float(np.max(np.abs(a-b)/np.maximum(np.maximum(np.abs(a),np.abs(b)),1e-15),initial=0.))}

def compare(a,b):
    if a.keys()!=b.keys(): raise RuntimeError("state names differ")
    results={k:error(a[k],b[k]) for k in a}
    return {"states":len(results),"nonfinite_or_shape_errors":[k for k,v in results.items() if "error" in v],
            "max_abs":max((v.get("max_abs",0.) for v in results.values()),default=0.),
            "max_relative":max((v.get("max_relative",0.) for v in results.values()),default=0.),
            "mismatches":{k:v for k,v in results.items() if "error" in v or (v["max_abs"]>1e-12 and v["max_relative"]>1e-8)}}

def tracer_data(rates):
    instances={"T":{"model":"tracer","parameters":{"conserved":True},"initialization":{"c":2.}}}
    for i,x in enumerate(rates):
        k=f"S{i}"
        instances[k+"_data"]={"model":"interior_constant","parameters":{"value":x}}
        instances[k]={"model":"interior_source","coupling":{"target":"T/c","source":k+"_data/data"}}
    instances["surface"]={"model":"constant_surface_flux","parameters":{"flux":3.},"coupling":{"target":"T/c"}}
    instances["bottom_data"]={"model":"horizontal_constant","parameters":{"value":-1.}}
    instances["bottom"]={"model":"external_bottom_flux","coupling":{"target":"T/c","flux":"bottom_data/data"}}
    return {"instances":instances}

def tracer(folder):
    out=[]
    for shape,h in [((),2.),((4,),np.array([.5,1.,2.,4.]))]:
        for i,rs in enumerate(([.1],[.1,.2,-.3],[.2,.2,.2,-.1],[.2,-.1,.2,.2])):
            data=tracer_data(rs)
            m=model(data,folder,f"tracer_{len(shape)}_{i}",shape,h)
            m.findStateVariable("T/c").value=2.
            a=sources(m)["T/c"]
            expected=sum(rs)+2./np.asarray(h)
            inventory=np.asarray(m.get_conserved_quantities()).copy()
            names=[v.name for v in m.conserved_quantities]
            m.findStateVariable("T/c").value=5.
            sources(m)
            new=np.asarray(m.get_conserved_quantities()).copy()
            out.append({"shape":list(shape),"terms":rs,"rhs":error(a,expected),
                        "aggregate_names":names,"inventory_shape":list(inventory.shape),
                        "inventory_initial":inventory.tolist(),"inventory_after":new.tolist(),
                        "inventory_response":error(new-inventory,np.asarray([3.*np.asarray(h)])) if len(names)==1 else {"error":"unexpected aggregate count"}})
    return out

def independent_inventory(m,data,h):
    shape=np.asarray(h).shape
    totals={k:np.zeros(shape) for k in ("total_carbon","total_nitrogen","total_phosphorus","total_silicate")}
    ersem=any(x["model"].startswith("ersem/") for x in data["instances"].values())
    # Independent interior contribution only. In ERSEM the bottom stock is
    # excluded from this oracle, so test inventory deltas on pelagic states.
    for v in m.interior_state_variables:
        inst,var=v.name.split("/",1); a=np.asarray(v.value)
        if not ersem:
            totals["total_nitrogen"]+=a*h
        elif var=="c":
            totals["total_carbon"]+=a*h*(1. if inst=="O3" else 1./12.011)
            if data["instances"][inst]["model"]=="ersem/mesozooplankton":
                par=data["instances"][inst]["parameters"]
                totals["total_nitrogen"]+=a*h*par["qnc"]
                totals["total_phosphorus"]+=a*h*par["qpc"]
        elif var in ("n","p","s"):
            totals[{"n":"total_nitrogen","p":"total_phosphorus","s":"total_silicate"}[var]]+=a*h
    return totals

def model_contract(data,folder,label):
    out=[]
    for shape,h in [((),2.),((4,),np.array([.5,1.,2.,4.]))]:
        a=model(data,folder,label+"_base_"+str(len(shape)),shape,h)
        perm=copy.deepcopy(data);perm["instances"]=dict(reversed(list(perm["instances"].items())))
        b=model(perm,folder,label+"_reversed_"+str(len(shape)),shape,h)
        initial={v.name:np.array(v.value,copy=True) for v in a.state_variables}
        for v in b.state_variables:v.value=initial[v.name]
        order=[]
        for i,factor in enumerate((.5,1.,2.,1.)):
            for m in (a,b):
                for v in m.state_variables:
                    # Perturb only pelagic biomass/state; do not scale geometry.
                    x=initial[v.name]
                    if v.name in {w.name for w in m.interior_state_variables}:
                        # Positive concentrations and consistent component quotas.
                        x=x*factor
                    v.value=x
            sa=sources(a,i*900.);sb=sources(b,i*900.)
            order.append({"factor":factor,**compare(sa,sb)})
        # Repeated call at the same state/time must not accumulate stale sources.
        first=sources(a,2700.);second=sources(a,2700.)
        repeat=compare(first,second)
        old=independent_inventory(a,data,h)
        agg_names=[v.name for v in a.conserved_quantities]
        agg_a=np.asarray(a.get_conserved_quantities()).copy()
        for v in a.interior_state_variables:
            # Perturb all interior pools while leaving bottom inventory fixed.
            v.value=np.asarray(v.value)*1.1
        sources(a,3600.)
        new=independent_inventory(a,data,h)
        agg_b=np.asarray(a.get_conserved_quantities()).copy()
        checks={}
        for j,k in enumerate(agg_names):
            if k in old: checks[k]=error(agg_b[j]-agg_a[j],new[k]-old[k])
        out.append({"shape":list(shape),"order":order,"repeat":repeat,
                    "aggregate_names":agg_names,"aggregate_delta":checks,
                    "missing_expected_aggregates":sorted(set(k for k,x in old.items() if np.any(x!=0))-set(agg_names))})
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--fabm",type=Path,required=True);p.add_argument("--ersem",type=Path,required=True);p.add_argument("--case",required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True);folder=a.output.parent
    if a.case=="tracer": fn=lambda:tracer(folder)
    else:
        if a.case=="ersem":
            d=load(a.ersem/"testcases/fabm-ersem-26.02-dvm.yaml")
            for k in ("dm","dw","db"):d["instances"].pop(k,None)
        else:d=load(a.fabm/"testcases"/a.case)
        fn=lambda:model_contract(d,folder,"case")
    try:
        result={"status":"evaluated","case":a.case,"results":fn()}
    except Exception as e:
        result={"status":"test_error","case":a.case,"error":repr(e)}
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result,allow_nan=False))
    if result["status"]=="test_error":raise SystemExit(1)
if __name__=="__main__":main()
