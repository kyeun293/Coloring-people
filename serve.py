"""로컬 서버를 켜고 브라우저로 앱을 엽니다.  사용: py serve.py  (끄기: Ctrl+C)"""
import functools
import http.server
import os
import threading
import webbrowser

PORT = 5500
ROOT = os.path.dirname(os.path.abspath(__file__))
URL = f"http://localhost:{PORT}/web/"

handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=ROOT)
server = http.server.ThreadingHTTPServer(("localhost", PORT), handler)

print(f"서버 실행 중: {URL}")
print("끄려면 Ctrl+C")
threading.Timer(0.5, webbrowser.open, args=(URL,)).start()

try:
    server.serve_forever()
except KeyboardInterrupt:
    print("\n서버 종료")
    server.server_close()
