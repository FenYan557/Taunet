import re, sys, json, io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

raw = open(sys.argv[1], encoding="utf-8", errors="replace").read()
lines = [re.sub(r"^\[\s*\d+s\] ", "", ln) for ln in raw.splitlines()]
txt = "\n".join(lines)
i = txt.find('[["')
if i < 0:
    i = txt.find("[\n [")
data, _ = json.JSONDecoder().raw_decode(txt[i:])

out = sys.argv[2]
json.dump(data, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("runs:", len(data))
for name, _ in data:
    print(name)
