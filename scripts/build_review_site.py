#!/usr/bin/env python3
"""Build a standalone local listening page for one processed song."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    phrase_manifest = args.work_dir / "review_manifest.json"
    if phrase_manifest.exists():
        items = json.loads(phrase_manifest.read_text(encoding="utf-8"))
        diagnostics_path = args.work_dir / "alignment_diagnostics.json"
        diagnostics = {
            item["name"]: item
            for item in json.loads(diagnostics_path.read_text(encoding="utf-8"))
        } if diagnostics_path.exists() else {}
        for item in items:
            item.update(
                id=item["name"],
                audio_path=f"raw/wavs/{item['name']}.wav",
                start_seconds=item["start"],
                end_seconds=item["end"],
                alignment_confidence=diagnostics.get(item["name"], {}).get(
                    "ctc_phone_similarity", item["min_alignment_confidence"]
                ),
                pronunciation_ko="",
                translation_ko="",
            )
        page_title = "DiffSinger 일본어 프레이즈 검수"
        page_description = "단어를 자르지 않은 프레이즈입니다. 가사 일치·리드 보컬 청결도·화음 여부를 확인하세요."
        storage_key = "vocal-synthesis-diffsinger-japanese-review-v1"
        download_name = "diffsinger-japanese-review-decisions.json"
    else:
        items = json.loads(
            (args.work_dir / "metadata" / "training_manifest_draft.json").read_text(encoding="utf-8")
        )
        song_number = int(args.work_dir.name.removeprefix("song_"))
        song_id = f"{song_number:03d}"
        page_title = f"{song_number}번 곡 보컬 클립 검수"
        page_description = "자동 통과도 승인된 데이터가 아닙니다. 보컬이 깨끗한지 듣고 상태를 지정하세요."
        storage_key = f"vocal-synthesis-song-{song_id}-review-v4"
        download_name = f"song-{song_id}-review-decisions.json"
    args.output.mkdir(parents=True, exist_ok=True)
    for item in items:
        item["audio_url"] = os.path.relpath(
            args.work_dir / item["audio_path"], start=args.output
        )
    payload = json.dumps(items, ensure_ascii=False).replace("</script>", "<\\/script>")
    html = f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{page_title}</title><style>
:root{{color-scheme:dark;--bg:#101116;--card:#191b22;--line:#30333f;--ink:#f3f4f6;--muted:#a9adba;--accent:#a78bfa;--ok:#4ade80;--warn:#fbbf24;--bad:#fb7185}}*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}main{{max-width:1050px;margin:auto;padding:28px 18px 56px}}h1{{font-size:24px;margin:0 0 7px}}p{{color:var(--muted);margin:0 0 20px}}.bar{{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:18px}}button,select{{border:1px solid var(--line);background:#252834;color:var(--ink);border-radius:8px;padding:8px 10px;font:inherit;cursor:pointer}}button:hover{{border-color:var(--accent)}}.count{{margin-left:auto;color:var(--muted)}}.list{{display:grid;gap:10px}}article{{display:grid;grid-template-columns:92px 1fr auto;gap:12px;align-items:center;padding:13px;border:1px solid var(--line);border-radius:11px;background:var(--card)}}article.approved{{border-left:4px solid var(--ok)}}article.hold,article.harmony{{border-left:4px solid var(--warn)}}article.reject{{border-left:4px solid var(--bad)}}.meta{{font-size:12px;color:var(--muted)}}.text{{font-size:17px;margin:3px 0}}.ko{{font-size:13px;color:var(--muted);margin-bottom:5px}}audio{{width:100%;height:34px}}.actions{{display:flex;gap:6px;flex-wrap:wrap;justify-content:flex-end}}.actions button{{font-size:12px;padding:6px 8px}}@media(max-width:680px){{article{{grid-template-columns:1fr}}.actions{{justify-content:flex-start}}.count{{margin-left:0}}}}
</style></head><body><main><h1>{page_title}</h1><p>{page_description}</p><div class="bar"><select id="filter"><option value="all">전체</option><option value="unreviewed">미검수</option><option value="approved">승인</option><option value="hold">보류</option><option value="harmony">화음/더블링</option><option value="reject">제외</option></select><button id="export">검수 결과 저장</button><button id="clear">선택 초기화</button><span class="count" id="count"></span></div><section class="list" id="list"></section></main><script>
const clips={payload},key='{storage_key}',state=JSON.parse(localStorage.getItem(key)||'{{}}');
const list=document.getElementById('list'),filter=document.getElementById('filter'),count=document.getElementById('count');
function setStatus(id,value){{state[id]=value;localStorage.setItem(key,JSON.stringify(state));render()}}
function render(){{const mode=filter.value,shown=clips.filter(c=>mode==='all'||(mode==='unreviewed'&&!state[c.id])||state[c.id]===mode);count.textContent=`${{shown.length}} / ${{clips.length}} clips`;list.innerHTML='';for(const c of shown){{const status=state[c.id]||'unreviewed',el=document.createElement('article');el.className=status;el.innerHTML=`<div><b>${{c.id}}</b><div class="meta">${{c.start_seconds}}–${{c.end_seconds}}s</div><div class="meta">정렬 ${{Math.round(c.alignment_confidence*100)}}%</div></div><div><div class="text">${{c.text}}</div><div class="ko">${{c.pronunciation_ko}} · ${{c.translation_ko}}</div><audio controls preload="none" src="${{c.audio_url}}"></audio></div><div class="actions"><button data-v="approved">승인</button><button data-v="hold">보류</button><button data-v="harmony">화음/더블</button><button data-v="reject">제외</button></div>`;el.querySelectorAll('button').forEach(b=>b.onclick=()=>setStatus(c.id,b.dataset.v));list.appendChild(el)}}}}
filter.onchange=render;document.getElementById('clear').onclick=()=>{{if(confirm('모든 선택을 지울까요?')){{localStorage.removeItem(key);Object.keys(state).forEach(k=>delete state[k]);render()}}}};document.getElementById('export').onclick=()=>{{const decisions=clips.map(c=>({{id:c.id,text:c.text,status:state[c.id]||'unreviewed'}})),a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(decisions,null,2)],{{type:'application/json'}}));a.download='{download_name}';a.click();URL.revokeObjectURL(a.href)}};render();
</script></body></html>'''
    (args.output / "index.html").write_text(html, encoding="utf-8")
    print(f"Built review page for {len(items)} clips at {args.output / 'index.html'}")


if __name__ == "__main__":
    main()
