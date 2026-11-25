"""Build the Comet reading-note HTML preview. Requires Python-Markdown.

Run from the repository root: python notes/scripts/build_comet_preview.py
The preview keeps relative links to the notes assets, code and data.
"""
from pathlib import Path
from urllib.parse import unquote, urlsplit, quote
import os
import re
import markdown

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'notes/Comet_2024_2025_GPU_DSMC_Reading_Notes.md'
OUTPUT = ROOT / 'notes/previews/comet-2024-2025.html'

CSS = '''
body{margin:0;background:#f1f4f7;color:#243044;font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1180px;margin:auto;padding:32px 40px 60px;background:white}
h1{font-size:30px;color:#153c59}h2{margin-top:42px;padding-bottom:8px;border-bottom:1px solid #d8e2eb}h3{margin-top:28px}
a{color:#12639e}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.7}
td,th{border:1px solid #d8e2eb;padding:10px;text-align:left;vertical-align:top}th{background:#edf3f8}
img{display:block;max-width:100%;height:auto;margin:20px 0}pre{background:#f1f5f8;padding:18px;overflow-x:auto;font-size:14px;line-height:1.5}
code{font-family:Consolas,monospace}blockquote{margin:18px 0;padding:6px 18px;border-left:4px solid #8eafc7;background:#f4f8fb}
summary{cursor:pointer;color:#12639e;font-weight:600}footer{margin-top:40px;padding-top:16px;border-top:1px solid #d8e2eb;color:#58677a;font-size:14px}
@media(max-width:760px){main{padding:20px 14px}h1{font-size:25px}table{display:block;overflow-x:auto}}
'''


def rebase(match):
    prefix, address, suffix = match.groups()
    if address.startswith(('#', 'data:')) or urlsplit(address).scheme:
        return match.group(0)
    path, separator, fragment = address.partition('#')
    target = (SOURCE.parent / unquote(path)).resolve()
    if not target.exists():
        raise FileNotFoundError(f'Broken source link: {address}')
    relative = Path(os.path.relpath(target, OUTPUT.parent)).as_posix()
    return prefix + quote(relative, safe='/._-~') + separator + fragment + suffix


def main():
    text = SOURCE.read_text(encoding='utf-8').replace('<details>', '<details markdown="1">')
    body = markdown.markdown(text, extensions=['tables', 'fenced_code', 'md_in_html'])
    body = re.sub(r'((?:src|href)=["\'])([^"\']+)(["\'])', rebase, body)
    body += '<footer>正文维护于 notes/Comet_2024_2025_GPU_DSMC_Reading_Notes.md；本页由生成脚本更新。</footer>'
    document = '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
    document += '<meta name="viewport" content="width=device-width,initial-scale=1">'
    document += '<title>Comet 2D/3D：GPU 实现与强弱扩展分析</title><style>' + CSS + '</style></head>'
    document += '<body><main>' + body + '</main></body></html>'
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(document, encoding='utf-8')
    print(f'Updated {OUTPUT}')


if __name__ == '__main__':
    main()
