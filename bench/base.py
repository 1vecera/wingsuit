import json,subprocess,time,os,base64,urllib.request,sys,statistics as st
env=dict(os.environ); P=os.path.expanduser("~/.local/share/omarchy-computer-use/bin/agentdesk")
p=subprocess.Popen(["python3","-B",P,"mcp"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
n=0
def rpc(m,pa):
    global n; n+=1; p.stdin.write(json.dumps({"jsonrpc":"2.0","id":n,"method":m,"params":pa})+"\n"); p.stdin.flush()
    while True:
        r=json.loads(p.stdout.readline())
        if r.get("id")==n: return r
def call(t,**a):
    t0=time.time(); r=rpc("tools/call",{"name":t,"arguments":a}); return time.time()-t0,r
log=lambda: json.load(urllib.request.urlopen("http://127.0.0.1:8791/log"))
rpc("initialize",{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"bench","version":"0"}})
d,r=call("desktop",action="start"); print("start",round(d,2),str(r)[:200])
d,r=call("open",command="chromium --disable-extensions --app=http://127.0.0.1:8791/"); time.sleep(3)
print(call("windows",action="maximize")[0])
time.sleep(1); d,r=call("computer",action="screenshot"); img=[c for c in r["result"]["content"] if c["type"]=="image"][0]
raw=base64.b64decode(img["data"]); open("base.png","wb").write(raw); print("shot",round(d*1000),"ms",len(raw)//1024,"KB"); 
if len(sys.argv)>1: p.stdin.close(); sys.exit()
W=json.loads(subprocess.run(["true"],capture_output=True,text=True).stdout or "null")
out=[]
for k in range(10):
    e=[x for x in log() if x["k"]=="placed"][-1]; oy=800-int(e["h"]); ox=1280-int(e["w"])
    t0=time.time(); d,_=call("computer",action="left_click",coordinate=[int(float(e["x"]))+ox,int(float(e["y"]))+oy])
    time.sleep(.05); h=[x for x in log() if x["k"]=="hit" and x["t"]>t0]; out.append((d,(h[0]["t"]-t0) if h else None)); print(round(d*1000),h and round((h[0]["t"]-t0)*1000))
print("median call ms",round(st.median(o[0] for o in out)*1000),"median to click ms",round(st.median(o[1] for o in out if o[1])*1000), "hits",sum(o[1] is not None for o in out))
for a in (dict(action="type",text="hello"),dict(action="key",text="Tab"),dict(action="screenshot")): print(a,round(call("computer",**a)[0]*1000))
call("desktop",action="stop")
