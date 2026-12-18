"""Pass a Wayland connection through, lowering the client's xdg_wm_base bind from 6 to 5."""
import array, os, socket, struct, sys, threading
rt=os.environ["XDG_RUNTIME_DIR"]; src,dst=sys.argv[1:3]
def pump(a,b,patch):
    key=b"xdg_wm_base\0"
    try:
        while True:
            data,anc,_,_=a.recvmsg(65536,socket.CMSG_SPACE(28*4))
            if not data: break
            fds=[f for l,t,d in anc for f in array.array("i",d[:len(d)-len(d)%4])]
            if patch and key in data:
                data=bytearray(data); i=data.index(key)+len(key)
                if struct.unpack_from("<I",data,i)[0]==6: struct.pack_into("<I",data,i,5)
                data=bytes(data)
            n=b.sendmsg([data],[(socket.SOL_SOCKET,socket.SCM_RIGHTS,array.array("i",fds))] if fds else [])
            while n<len(data): n+=b.send(data[n:])
            for f in fds: os.close(f)
    except OSError: pass
    for s in (a,b):
        try: s.shutdown(socket.SHUT_RDWR)
        except OSError: pass
p=f"{rt}/{dst}"
if os.path.exists(p): os.unlink(p)
l=socket.socket(socket.AF_UNIX); l.bind(p); l.listen()
while True:
    c,_=l.accept(); s=socket.socket(socket.AF_UNIX); s.connect(f"{rt}/{src}")
    threading.Thread(target=pump,args=(c,s,True),daemon=True).start(); threading.Thread(target=pump,args=(s,c,False),daemon=True).start()
