"""Build an offline, self-contained review UI next to the exported WAV tree."""

import hashlib
import json
import math
import re
from pathlib import Path


def write_review(out, rows, summary):
    """Write listen.html. No audio or private paths are embedded in the page."""
    out = Path(out)
    names = {str(x["speaker_id"]): str(x["speaker"]) for x in summary}
    items = []
    ids = set()
    for row in rows:
        uid = str(row["id"])
        path = str(row["wav_path"]).replace("\\", "/")
        if not re.fullmatch(r"wavs/(?:[\w-]+/)*[\w.-]+\.wav", path, re.IGNORECASE):
            raise ValueError(f"Đường dẫn WAV không hợp lệ: {path!r}")
        if not uid or uid in ids:
            raise ValueError(f"Mã clip trống hoặc trùng: {uid!r}")
        ids.add(uid)
        item = {k: str(row.get(k, "")) for k in ("speaker_id", "style", "split", "text", "mode")}
        item.update(id=uid, wav_path=path)
        for field in ("duration", "cer", "similarity"):
            val = row.get(field)
            item[field] = round(float(val), 5) if val is not None and math.isfinite(float(val)) else None
        items.append(item)
    data = json.dumps({"names": names, "items": items}, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(data.encode("utf-8")).hexdigest()[:20]
    # A transcript that includes </script> must remain inert in the JSON script element.
    data = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    html = _PAGE.replace("%%DIGEST%%", digest).replace("%%DATA%%", data)
    dest = out / "listen.html"
    dest.write_text(html, encoding="utf-8")
    return dest


_PAGE = r"""<!doctype html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; media-src 'self' file:; base-uri 'none'; form-action 'none'">
<title>MatchaVN · Nghe kiểm dữ liệu</title>
<style>
*{box-sizing:border-box}
:root{--ink:#182d37;--muted:#4e6672;--border:#d5e1e3;--teal:#006756;--mint:#dcf5ed;--rose:#9b3225;--coral:#ffefe8}
body{font:15px/1.5 system-ui,"Segoe UI",sans-serif;margin:0;color:var(--ink);background:#f3f7f6}
header{background:#122d38;color:#f4faf9}
.wrap{max-width:1160px;padding:0 24px;margin:auto}
.flex{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header .wrap{padding-top:20px;padding-bottom:20px;justify-content:space-between}
.logo{font-weight:650;font-size:18px;color:#a0eed3}
header button{border:1px solid #3d6068;color:#fff;background:#24454f}
button,select,input,textarea{font:inherit;color:inherit;border:1px solid #bfd0d2;background:white;border-radius:9px;padding:9px 12px;min-width:0}
select{width:100%;font-size:14px;padding:10px}
button{font-weight:600;cursor:pointer;font-size:14px}
button:hover:not(:disabled){filter:brightness(.95)}
button:disabled{opacity:.5;cursor:default}
:focus-visible{outline:3px solid #28ab95;outline-offset:2px}
h1{font-size:clamp(24px,4vw,32px);line-height:1.2;margin:24px 0 7px;letter-spacing:-.03em}
h2{font-size:21px;line-height:1.3;margin:10px 0 5px}
p{margin:7px 0}
footer,p,small{color:var(--muted)}
small{font-size:13px}
.export{color:#103c36;background:#a7efda;border-color:transparent}
.keep{color:white;background:var(--teal);border-color:transparent}
.drop{color:var(--rose);background:#fff8f5;border-color:#e8c4bb}
.track{display:flex;border-radius:8px;background:#dbe6e7;height:7px;margin:9px 0;overflow:hidden}
#good{background:#10816b}#bad{background:#dc7352}
.bar{justify-content:space-between;font-variant-numeric:tabular-nums;margin-top:18px;font-size:14px}
.filters{display:grid;grid-template-columns:1.7fr 1fr 1.25fr 1.5fr auto;align-items:end;gap:12px;margin:22px 0 12px}
label{font-size:13px;display:grid;gap:5px;font-weight:600;min-width:0}
select,textarea{font-weight:400}
.random{color:#006657;background:#fff;border-color:#95beb3}
.layout{display:grid;grid-template-columns:minmax(0,1.75fr) minmax(280px,1fr);gap:16px;margin-top:18px;align-items:start}
section,aside{background:white;border:1px solid var(--border);border-radius:15px;overflow:hidden}
section{padding:24px}
#url{display:block;font:12px/1.6 monospace;overflow-wrap:anywhere}
.pill{display:inline-flex;border-radius:20px;background:#eff4f6;color:#365364;padding:3px 10px;font-size:12px;font-weight:650;max-width:100%;overflow-wrap:anywhere}
.y{background:var(--mint);color:var(--teal)}.n{background:var(--coral);color:var(--rose)}
#state{margin-left:auto}
audio{display:block;width:100%;height:48px;margin:18px 0 12px}
.numbers{display:grid;grid-template-columns:1fr 1fr 1fr;margin:14px 0}
.numbers div{display:grid;border-left:2px solid #b8dbd2;padding-left:10px;min-width:0}
.numbers b{font-size:18px;font-variant-numeric:tabular-nums}
#help{font-size:13px;margin:10px 0 18px}
textarea{padding:12px 14px;line-height:1.6;resize:vertical;font-size:17px;width:100%;height:7.8em}
.actions{margin-top:16px}
.actions button{padding:10px 14px}
.nav{border-top:1px solid var(--border);padding-top:16px;margin-top:18px;justify-content:space-between}
aside .flex{justify-content:space-between;padding:14px 16px}
aside button{display:block;width:100%;font-size:13px;border:0;border-top:1px solid #e4ebed;padding:11px 15px;text-align:left;border-radius:0}
aside button.active{border-left:4px solid #008374;background:#e9f8f2;padding-left:11px}
aside button:focus-visible{outline-offset:-3px}
aside button span{display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:400;margin-top:5px}
aside button em{float:right;font-style:normal;color:var(--muted);font-weight:500}
aside button strong{margin-left:6px;color:var(--teal)}
aside button strong.no{color:var(--rose)}
#warning,#error,#notice{background:var(--coral);color:#822f1c;border-radius:8px;padding:9px 12px;font-size:14px;margin:10px 0}
#notice{background:var(--mint);color:var(--teal)}
#warning:empty,#error:empty,#notice:empty,[hidden]{display:none!important}
#empty{margin:25px 0}
footer{font-size:14px;margin:20px 0 40px;padding-bottom:20px}
summary{font-weight:600;cursor:pointer}
code{font-family:monospace;overflow-wrap:anywhere}
@media(max-width:850px){.filters{grid-template-columns:1.6fr 1fr 1.1fr}.filters label:last-of-type{grid-column:span 2}.layout{grid-template-columns:1fr}.wrap{padding:0 15px}section{padding:18px}}
@media(max-width:530px){.wrap{padding:0 12px}header .wrap{padding-top:14px;padding-bottom:14px}.filters{grid-template-columns:1fr 1fr;gap:9px}.filters label:first-of-type{grid-column:span 2}.filters label:last-of-type{grid-column:auto}.actions button{padding:9px 10px}.numbers small{font-size:12px}.numbers b{font-size:16px}.numbers div{padding-left:6px}section{padding:14px}.bar{gap:5px}button{font-size:13px}header .flex{gap:8px}#state{margin-left:0}}
</style>
</head>
<body>
<header><div class="wrap flex"><div class="logo flex"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 26" width="36" height="26" aria-hidden="true"><path d="M3 10v6m6-10v14m6-17v20m6-15v10m6-13v16m6-11v6" stroke="currentColor" stroke-width="3" stroke-linecap="round" fill="none"/></svg> MatchaVN</div>
<div class="flex"><button id="importBtn">Nhập quyết định</button><input type="file" id="importFile" accept=".json" hidden><button class="export" id="export">Tải review.json</button></div></div></header>
<main class="wrap">
<h1>Nghe kiểm dữ liệu</h1>
<p>Mở <code>listen.html</code> sau khi giải nén, giữ thư mục <code>wavs/</code> bên cạnh. Kiểm tra giọng, nhạc nền, phần cắt và lời chép.</p>
<div class="bar flex"><b id="summary"></b><span id="counts"></span></div>
<div class="track"><div id="good"></div><div id="bad"></div></div>
<div id="warning" role="alert"></div>
<small id="storage"></small>
<div class="filters">
<label>Người đọc<select id="speaker"><option value="">Tất cả giọng</option></select></label>
<label>Tập dữ liệu<select id="split"><option value="">Tất cả</option><option value="train">Train</option><option value="val">Validation</option></select></label>
<label>Quyết định<select id="decision"><option value="">Tất cả</option><option value="new">Chưa duyệt</option><option value="keep">Đã giữ</option><option value="drop">Đã loại</option></select></label>
<label>Thứ tự<select id="sort"><option value="low">Tương đồng thấp nhất</option><option value="cer">CER cao nhất</option><option value="random">Ngẫu nhiên</option><option value="orig">Thứ tự gốc</option></select></label>
<button id="random" class="random">Lấy mẫu ngẫu nhiên</button>
</div>
<div id="notice" role="status"></div>
<section hidden id="empty">Không có đoạn phù hợp. Thử đổi bộ lọc hoặc kiểm tra báo cáo sàng lọc.</section>
<div id="layout" class="layout">
<section>
<div class="flex"><span class="pill" id="style"></span><span class="pill" id="partition"></span><span id="state" class="pill"></span></div>
<h2 id="title"></h2>
<small id="url"></small>
<audio id="audio" controls preload="metadata"></audio>
<div role="alert" id="error"></div>
<div class="numbers">
<div><small>Thời lượng</small><b id="duration"></b></div>
<div><small>Độ tương đồng</small><b id="similarity"></b></div>
<div><small>CER đối chiếu</small><b id="cer"></b></div>
</div>
<p id="help"></p>
<label>Lời chép có thể sửa<textarea id="text" rows="4" spellcheck="false"></textarea></label>
<small id="edit">Nhấn Giữ để lưu lời đã sửa. Bấm Bỏ quyết định để trở lại lời chép ban đầu.</small>
<div class="flex actions"><button id="keep" class="keep">Giữ và tiếp tục</button><button id="drop" class="drop">Loại</button><button id="clear">Bỏ quyết định</button></div>
<div class="nav flex"><button id="prev">← Trước</button><small id="position"></small><button id="next">Tiếp →</button></div>
</section>
<aside><div class="flex"><b>Danh sách nghe</b><small id="range"></small></div><div id="clips"></div></aside>
</div>
<footer>
<details><summary>Cách nghe và lưu quyết định</summary>
<p>Chọn một giọng rồi bấm <b>Lấy mẫu ngẫu nhiên</b> để đảo thứ tự trong bộ lọc hiện tại. Nghe thử cả train lẫn validation. Sắp theo tương đồng thấp hoặc CER cao để rà các trường hợp cần chú ý. CER phản ánh mức bất đồng giữa hai mô hình chép lời ban đầu.</p>
<p><b>Giữ</b> khi âm thanh đúng giọng, rõ lời và đủ đầu cuối. <b>Loại</b> nếu lẫn người khác, nhạc rõ, méo tiếng hoặc mất chữ. Tên người đọc lấy từ danh mục. Cần nghe so sánh với mẫu biết trước để xác nhận.</p>
<p>Chỉ các quyết định đã bấm được lưu. Bấm <b>Tải review.json</b> trước khi chuyển máy. Nhập lại tệp này trên máy mới để tiếp tục. Các quyết định cũ cho mã trùng sẽ được thay thế sau khi xác nhận. Tệp tải xuống chỉ chứa mã đoạn, quyết định và lời đã sửa nếu có.</p>
</details>
</footer>
</main>
<script id="data" type="application/json">%%DATA%%</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const {items,names}=JSON.parse($('data').textContent);
const index=new Map(items.map(row=>[row.id,row]));
const key='matchavn.review.%%DIGEST%%';
const picks=new Map();
const speakerCounts=new Map();
let view=[],pos=0,baseline='',shuffled=[],timer,unsaved=false;
const savedLabel='Duyệt xong nhớ tải review.json để chuyển sang máy huấn luyện.';
function notify(s){clearTimeout(timer);$('notice').textContent=s;timer=setTimeout(()=>$('notice').textContent='',4800)}
function invalid(s){return typeof s!=='string'||!s.trim()||/[|\r\n\u0000]/u.test(s)}
function load(o){
 if(!o||typeof o!=='object'||Array.isArray(o))throw Error('Cần đối tượng JSON chứa mã đoạn.');
 const valid=[],unknown=[];
 for(const [id,d] of Object.entries(o)){
  if(!index.has(id)){unknown.push(id);continue}
  if(!d||!['keep','drop'].includes(d.action)||('text'in d&&invalid(d.text)))throw Error('Quyết định hoặc lời chép không hợp lệ.');
  const obj={action:d.action};
  if(obj.action==='keep'&&d.text!==undefined)obj.text=d.text.trim();
  valid.push([id,obj]);
 }
 return {valid,unknown};
}
function persist(){
 unsaved=true;
 try{localStorage.setItem(key,JSON.stringify(Object.fromEntries(picks)));$('warning').textContent='';
 $('storage').textContent='Đã lưu quyết định trong trình duyệt này. '+savedLabel;}
 catch(e){$('warning').textContent='Không lưu được vào trình duyệt. Hãy tải review.json trước khi thoát trang.';}
}
$('storage').textContent=savedLabel;
try{
 const previous=localStorage.getItem(key);
 if(previous){for(const [id,d] of load(JSON.parse(previous)).valid)picks.set(id,d);
 $('storage').textContent='Đã khôi phục các quyết định trên trình duyệt này. '+savedLabel;}
}catch(e){$('warning').textContent='Không đọc được bản lưu trình duyệt. Có thể nhập review.json nếu đã lưu.';}
for(const x of items)speakerCounts.set(x.speaker_id,1+(speakerCounts.get(x.speaker_id)||0));
for(const id of [...speakerCounts.keys()].sort((a,b)=>Number(a)-Number(b))){
 $('speaker').add(new Option(id+' · '+(names[id]||'Chưa có tên')+' ('+speakerCounts.get(id)+')',id));
}
function action(row){return picks.get(row.id)?.action||'new'}
function caption(row){return picks.get(row.id)?.text??row.text}
function shuffle(){
 shuffled=items.slice();
 for(let i=shuffled.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[shuffled[i],shuffled[j]]=[shuffled[j],shuffled[i]];}
}
function apply(){
 const s=$('speaker').value,t=$('split').value,a=$('decision').value,sort=$('sort').value;
 view=(sort==='random'?shuffled:items).filter(x=>(!s||x.speaker_id===s)&&(!t||x.split===t)&&(!a||action(x)===a));
 if(sort==='low')view.sort((x,y)=>(x.similarity??2)-(y.similarity??2));
 if(sort==='cer')view.sort((x,y)=>(y.cer??-1)-(x.cer??-1));
}
function progress(){
 let count=0;for(const d of picks.values())count+=Number(d.action==='keep');
 const bad=picks.size-count;
 $('summary').textContent=speakerCounts.size+' giọng · Đã duyệt '+picks.size+' / '+items.length+' đoạn';
 $('counts').textContent='Giữ '+count+'  ·  Loại '+bad;
 $('good').style.width=(100*count/(items.length||1))+'%';$('bad').style.width=(100*bad/(items.length||1))+'%';
 $('export').disabled=!picks.size;
}
function display(){
 progress();$('error').textContent='';$('audio').pause();
 $('layout').hidden=!view.length;$('empty').hidden=!!view.length;
 if(!view.length){baseline='';$('text').value='';$('audio').removeAttribute('src');return}
 pos=Math.max(0,Math.min(pos,view.length-1));
 const row=view[pos],a=action(row);
 $('title').textContent=row.speaker_id+' · '+(names[row.speaker_id]||'Chưa có tên');
 $('url').textContent=row.wav_path;
 $('state').className='pill '+(a==='keep'?'y':a==='drop'?'n':'');
 $('state').textContent={new:'Chưa duyệt',drop:'Đã loại',keep:'Đã giữ'}[a];
 $('style').textContent=row.style;$('partition').textContent=row.split;
 $('audio').src=row.wav_path;
 $('duration').textContent=row.duration==null?'—':row.duration.toFixed(2)+' s';
 $('cer').textContent=row.cer==null?'—':(100*row.cer).toFixed(2)+'%';
 $('similarity').textContent=row.similarity==null?'—':row.similarity.toFixed(3);
 $('help').textContent=row.mode==='reference'?'Đối chiếu giọng với mẫu tham chiếu.':'So với nhóm giọng chính. Danh tính người đọc chưa được xác minh.';
 baseline=caption(row);$('text').value=baseline;
 $('prev').disabled=pos===0;$('next').disabled=pos===view.length-1;$('clear').disabled=a==='new';
 $('position').textContent=(pos+1)+' / '+view.length;
 const first=Math.max(0,Math.min(pos-3,view.length-8)),last=Math.min(first+8,view.length);
 $('range').textContent=(first+1)+'–'+last+' / '+view.length;
 $('clips').replaceChildren();
 for(let i=first;i<last;i++){
  const e=view[i],button=document.createElement('button'),meta=document.createElement('em'),tag=document.createElement('strong'),line=document.createElement('span');
  meta.textContent='Điểm '+(e.similarity==null?'—':e.similarity.toFixed(2));
  tag.textContent={new:'',drop:'Loại',keep:'Giữ'}[action(e)];if(action(e)==='drop')tag.className='no';
  line.textContent=caption(e);
  button.append(meta,(i+1)+' · ID '+e.speaker_id,tag,line);button.className=i===pos?'active':'';
  button.onclick=()=>go(i);$('clips').append(button);
 }
}
function dirty(){return $('text').value!==baseline}
function discard(){return !dirty()||confirm('Bỏ phần sửa chưa lưu của đoạn này?')}
function go(i){if(!discard())return;pos=i;display()}
function decide(a){
 const row=view[pos];if(!row)return;
 const text=$('text').value.trim();
 if(a==='keep'&&invalid(text)){alert('Lời chép cần có nội dung trên một dòng và không chứa dấu |.');return}
 if(a!=='keep'&&!discard())return;
 if(a==='clear')picks.delete(row.id);
 else{const d={action:a};if(a==='keep'&&text!==row.text)d.text=text;picks.set(row.id,d);}
 persist();apply();if(a!=='clear'&&view[pos]?.id===row.id&&pos<view.length-1)pos++;
 display();
}
const filters=['speaker','split','decision','sort'],lastFilter={};
for(const id of filters){
 lastFilter[id]=$(id).value;
 $(id).onchange=()=>{
  if(!discard()){$(id).value=lastFilter[id];return}
  lastFilter[id]=$(id).value;
  if(id==='sort'&&$(id).value==='random')shuffle();
  pos=0;apply();display();
 };
}
$('random').onclick=()=>{$('sort').value='random';$('sort').onchange()};
$('prev').onclick=()=>go(pos-1);$('next').onclick=()=>go(pos+1);
$('keep').onclick=()=>decide('keep');$('drop').onclick=()=>decide('drop');$('clear').onclick=()=>decide('clear');
$('audio').onerror=()=>{if($('audio').hasAttribute('src'))$('error').textContent='Không mở được WAV. Giải nén tệp và giữ nguyên đường dẫn hiển thị trên trình phát. Nếu đang xem bản xem trước, tải cả thư mục về máy rồi mở lại.'};
$('export').onclick=()=>{
 if(dirty()){alert('Còn lời chép đang sửa. Nhấn Giữ để lưu trước khi xuất.');return}
 const blob=new Blob([JSON.stringify(Object.fromEntries(picks),null,2)],{type:'application/json'});
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='review.json';
 document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),15000);
 unsaved=false;notify('Đã yêu cầu tải '+picks.size+' quyết định. Hãy kiểm tra tệp trước khi đóng.');
};
$('importBtn').onclick=()=>$('importFile').click();
$('importFile').onchange=async e=>{
 const f=e.target.files[0];e.target.value='';if(!f||!discard())return;
 try{
  const {valid,unknown}=load(JSON.parse(await f.text()));
  if(!valid.length)throw Error('Không tìm thấy mã đoạn phù hợp.');
  const overlap=valid.filter(([id])=>picks.has(id)).length;
  if(overlap&&!confirm('Thay thế '+overlap+' quyết định đã có cho các mã trùng?'))return;
  for(const [id,d] of valid)picks.set(id,d);
  persist();pos=0;apply();display();notify('Đã nhập '+valid.length+' quyết định. Bỏ qua '+unknown.length+' mã ngoài tập.');
 }catch(e){alert('Không thể nhập. '+e.message)}
};
window.addEventListener('beforeunload',e=>{if(dirty()||(unsaved&&$('warning').textContent)){e.preventDefault();e.returnValue=''}});
shuffle();apply();display();
</script>
</body></html>
"""
