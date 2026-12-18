import http.server,time,json,urllib.parse
EV=[]
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(s):
        u=urllib.parse.urlparse(s.path); b=b"ok"
        if u.path=="/ev": EV.append({**dict(urllib.parse.parse_qsl(u.query)),"t":time.time()})
        elif u.path=="/log": b=json.dumps(EV).encode()
        elif u.path.startswith("/pages/") and u.path[7:].isalpha(): b=open(f"pages/{u.path[7:]}.html","rb").read()
        else: b=open("task.html" if u.path=="/task" else "page.html","rb").read()
        s.send_response(200); s.send_header("Content-Type","text/html; charset=utf-8"); s.end_headers(); s.wfile.write(b)
    def log_message(s,*a): pass
http.server.ThreadingHTTPServer(("127.0.0.1",int(__import__("os").environ.get("PORT","8791"))),H).serve_forever()
