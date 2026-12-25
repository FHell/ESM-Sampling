import glob,re,math,sys
def ser(f,k):
    o=[]
    for l in open(f):
        m=re.match(r'round +(\d+) ',l)
        if m and int(m[1])%10==0 and int(m[1])>300: t=l.split(); o.append(float(t[t.index(k)+1]))
    return o
def st(x):
    n=len(x);m=sum(x)/n;y=[a-m for a in x];v=sum(a*a for a in y)/n;t=1
    for l in range(1,n):
        t+=2*sum(y[i]*y[i+l] for i in range(n-l))/n/v
        if l>=5*t:break
    return m,math.sqrt(v),max(t,1),math.sqrt(v*max(t,1)/n)
for name,a,b in (("40",1,3),("256",2,4)):
    for k in ("Khyd","Kphs","Kh2","op","gas_TWh","dump_TWh"):
        A,B=[st(ser(glob.glob(sys.argv[1]+"/*_%d/run.log"%i)[0],k)) for i in(a,b)]
        print(name,k,"tau rounds %.0f %.0f"%(10*A[2],10*B[2]),"apart %.1f errors, %.1f spreads"%((A[0]-B[0])/math.hypot(A[3],B[3]),(A[0]-B[0])/A[1]))
