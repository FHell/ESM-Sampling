# outliers per step from the logs of store_modes.jl:  python3 campaigns/H63/summary.py RUN.log ...
import re,sys
from statistics import median as m
for f in sys.argv[1:]:
    A,B,hi,lo=[],[],[],[]
    for l in open(f):
        q=re.search(r'1/3 (\d+); above 2 \d+, 3 (\d+)',l)
        if q: B.append(int(q[1])); A.append(int(q[2]))
        for z in (hi,lo):
            if l.strip().startswith('highest' if z is hi else 'lowest'):
                z+= [tuple(map(float,x)) for x in re.findall(r'([\d.e+-]+) \(90 % on (\d+) stores, one sign ([\d.]+)',l)]
    H=[x for x in hi if x[0]>3]; L=[x for x in lo if x[0]<1/3]
    print(f, len(A),'steps; per step above 3: median %g, largest %d; below 1/3: median %g, largest %d'%(m(A),max(A),m(B),max(B)))
    for n,z in(('above 3',H),('below 1/3',L)): print('  %s (of the five outermost): %d, extreme %g; stores that carry 90 %%: median %g; one sign: median %.2f, above 0.9 in %.0f %%'%(n,len(z),(max if z is H else min)(z)[0],m(x[1] for x in z),m(x[2] for x in z),100*sum(x[2]>.9 for x in z)/len(z)))
