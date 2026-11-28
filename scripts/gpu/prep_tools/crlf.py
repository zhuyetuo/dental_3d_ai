"""去掉文件里的 CR（Windows 换行）：python3 crlf.py 文件...（代替 sed，避免 PowerShell 吃掉引号）"""
import sys

for p in sys.argv[1:]:
    b = open(p, "rb").read()
    if b"\r" in b:
        open(p, "wb").write(b.replace(b"\r\n", b"\n"))
