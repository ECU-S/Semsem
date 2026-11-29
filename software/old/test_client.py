import socket, json
s = socket.create_connection(("127.0.0.1", 5000)); f = s.makefile("rw")
def call(**kw):
    f.write(json.dumps(kw) + "\n"); f.flush()
    return json.loads(f.readline())

print(call(id=1, cmd="reset"))
print(call(id=2, cmd="scan"))
print(call(id=3, cmd="line"))
print(call(id=4, cmd="follow", n=10))   # drives along the first piece
print(call(id=5, cmd="walk", n=3))
print(call(id=6, cmd="turn", deg=90))
print(call(id=7, cmd="walk", n=500))    # BAD_ARGS
print(call(id=8, cmd="follow", n=0))    # BAD_ARGS
print(call(id=9, cmd="nope"))           # UNKNOWN_CMD
print(call(id=10, cmd="truth"))