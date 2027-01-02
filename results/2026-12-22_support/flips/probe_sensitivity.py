"""Sensitivity of the D-A22 power figure to the loss model (k at the probe bounds; loss linear in changed answers). Usage, from the repo root: python3 results/2026-12-22_support/flips/probe_sensitivity.py"""
import sys,io,contextlib,re
p="results/2026-12-22_support/flips/power_task.py"
s=open(p).read().replace("__file__",repr(p)); sys.argv=["x","--questions","11180","--ratio","2.82","--disc","0.589"]
g={}
with contextlib.redirect_stdout(io.StringIO()): exec(s,g)
Phi=g["Phi"];c0=g["tc"];A=g["A"]
for cap in (.6,):
  for name,loss in (("k=0.44 (point)",lambda f:.4378*f*f),("k=0.21 (lower bound)",lambda f:.2086*f*f),("linear, 1.57/18.9 per changed answer",lambda f:.0828*f),("linear, lower bound 0.75/18.9",lambda f:.0397*f)):
    for half in (1,.5):
      E=[];V=[]
      for t in A:
        xo,xs,yo,ys=(min(2.82*v,cap) for v in c0[t,"u8"])
        E.append(half*(loss(xs)-loss(xo)+loss(ys)-loss(yo))/2); V.append(.589*(xo+xs+yo+ys)/11180/4)
      f=lambda I:Phi(sum(E[i] for i in I)/sum(V[i] for i in I)**.5-1.96)
      print(name,"half" if half<1 else "full","effect pp",[round(100*e,2) for e in E],"power mean %.2f | no Mistral %.2f | per pair"%(f([0,1,2]),f([1,2])),[round(f([i]),2) for i in range(3)])
print("changed answers, own/sib/own/sib:",{t:[round(min(2.82*v,.6),3) for v in c0[t,"u8"]] for t in A})
