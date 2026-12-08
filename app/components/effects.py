"""Interactive background: city skyline (real estate) + node network (AI) + click ripples + card spotlight.

Streamlit strips <script> from st.markdown, so the code is injected into the parent page once
(guarded by an element id, so reruns / page changes never duplicate it).
"""
from __future__ import annotations

import inspect
import json

import streamlit as st

_JS = r"""
(function(){
if(window.__aqarFx)return;window.__aqarFx=1;
var d=document,cv=d.createElement('canvas');cv.id='aqar-bg';d.body.appendChild(cv);
var cx=cv.getContext('2d'),W,H,D=Math.min(window.devicePixelRatio||1,2),m={x:-999,y:-999},nodes=[],blds=[],rings=[],sparks=[],
reduce=window.matchMedia('(prefers-reduced-motion:reduce)').matches;
function init(){
  nodes=[];var n=Math.min(80,Math.floor(W*H/18000));
  for(var i=0;i<n;i++)nodes.push({x:Math.random()*W,y:Math.random()*H*.8,vx:(Math.random()-.5)*.3,vy:(Math.random()-.5)*.3,r:Math.random()*1.4+.8,c:Math.random()<.7?'34,211,238':'167,139,250'});
  blds=[];var x=-10;
  while(x<W){var w=28+Math.random()*50,h=50+Math.random()*Math.min(220,H*.3),cols=Math.max(2,Math.floor(w/11)),rows=Math.max(2,Math.floor(h/14)),win=[];
    for(var j=0;j<cols*rows;j++)win.push(Math.random()<.16?(Math.random()<.7?1:2):0);
    blds.push({x:x,w:w,h:h,cols:cols,rows:rows,win:win});x+=w+3+Math.random()*8;}
}
function size(){W=innerWidth;H=innerHeight;cv.width=W*D;cv.height=H*D;cx.setTransform(D,0,0,D,0,0);init();draw(0);}
function draw(t){
  cx.clearRect(0,0,W,H);
  blds.forEach(function(b){
    var y=H-b.h;cx.fillStyle='rgba(120,150,220,.05)';cx.fillRect(b.x,y,b.w,b.h);
    cx.strokeStyle='rgba(120,150,220,.12)';cx.strokeRect(b.x+.5,y+.5,b.w-1,b.h-1);
    var cw=b.w/b.cols,rh=b.h/b.rows;
    for(var i=0;i<b.win.length;i++){
      var wx=b.x+(i%b.cols)*cw+cw*.25,wy=y+Math.floor(i/b.cols)*rh+rh*.25,near=Math.hypot(m.x-wx,m.y-wy)<150;
      if(!b.win[i]&&!near)continue;
      var f=.5+.5*Math.sin(t/1400+i*1.7+b.x),a=near?.75:.12+.28*f;
      cx.fillStyle=(b.win[i]==2)?'rgba(34,211,238,'+a+')':'rgba(251,191,36,'+a+')';
      cx.fillRect(wx,wy,cw*.5,rh*.45);
    }
  });
  for(var i=0;i<nodes.length;i++){
    var p=nodes[i],dx=m.x-p.x,dy=m.y-p.y,dd=Math.sqrt(dx*dx+dy*dy);
    if(!reduce){if(dd<180&&dd>1){p.x+=dx/dd*.35;p.y+=dy/dd*.35;}p.x+=p.vx;p.y+=p.vy;if(p.x<0||p.x>W)p.vx*=-1;if(p.y<0||p.y>H)p.vy*=-1;}
    cx.fillStyle='rgba('+p.c+',.7)';cx.beginPath();cx.arc(p.x,p.y,p.r,0,6.283);cx.fill();
    for(var j=i+1;j<nodes.length;j++){var q=nodes[j],ex=p.x-q.x,ey=p.y-q.y,e=ex*ex+ey*ey;
      if(e<16900){cx.strokeStyle='rgba('+p.c+','+(.16*(1-e/16900))+')';cx.beginPath();cx.moveTo(p.x,p.y);cx.lineTo(q.x,q.y);cx.stroke();}}
    if(dd<180){cx.strokeStyle='rgba(34,211,238,'+(.45*(1-dd/180))+')';cx.beginPath();cx.moveTo(p.x,p.y);cx.lineTo(m.x,m.y);cx.stroke();}
  }
  rings=rings.filter(function(r){return r.a>0});
  rings.forEach(function(r){r.r+=r.v;r.a-=.018;cx.strokeStyle='rgba('+r.c+','+Math.max(r.a,0)+')';cx.lineWidth=2;cx.beginPath();cx.arc(r.x,r.y,r.r,0,6.283);cx.stroke();});
  cx.lineWidth=1;
  sparks=sparks.filter(function(s){return s.l>0});
  sparks.forEach(function(s){s.x+=s.vx;s.y+=s.vy;s.vy+=.05;s.l-=.02;cx.fillStyle='rgba('+s.c+','+Math.max(s.l,0)+')';cx.fillRect(s.x,s.y,s.z,s.z);});
}
function loop(t){if(!d.hidden)draw(t);requestAnimationFrame(loop);}
addEventListener('resize',size);size();if(!reduce)requestAnimationFrame(loop);
addEventListener('pointerdown',function(e){if(reduce)return;
  rings.push({x:e.clientX,y:e.clientY,r:4,v:4,a:.9,c:'34,211,238'},{x:e.clientX,y:e.clientY,r:2,v:2.5,a:.7,c:'167,139,250'});
  for(var i=0;i<16;i++){var a=Math.random()*6.283,s=1.5+Math.random()*3.5;
    sparks.push({x:e.clientX,y:e.clientY,vx:Math.cos(a)*s,vy:Math.sin(a)*s-1.5,l:1,z:2+Math.random()*3,c:Math.random()<.5?'251,191,36':'34,211,238'});}});
addEventListener('pointermove',function(e){m.x=e.clientX;m.y=e.clientY;
  var c=e.target.closest&&e.target.closest('.card,.result-main,.hero');
  if(c){var r=c.getBoundingClientRect();c.style.setProperty('--mx',(e.clientX-r.left)+'px');c.style.setProperty('--my',(e.clientY-r.top)+'px');}});
})();
"""


def background_effects() -> None:
    """Inject the animated background once per browser tab (no-op on later reruns)."""
    try:
        if "unsafe_allow_javascript" in inspect.signature(st.html).parameters:
            st.html(f"<script>{_JS}</script>", unsafe_allow_javascript=True)
            return
    except (AttributeError, TypeError, ValueError):
        pass
    boot = ("<script>(function(){var p=window.parent;if(p.document.getElementById('aqar-fx'))return;"
            "var s=p.document.createElement('script');s.id='aqar-fx';s.textContent=" + json.dumps(_JS) + ";"
            "p.document.head.appendChild(s);})();</script>")
    import streamlit.components.v1 as components  # lazy: keeps import-smoke tests working with the stub
    components.html(boot, height=0)
