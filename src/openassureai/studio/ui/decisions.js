"use strict";
// One path: the list of decisions, one page for each, a form for someone new, and a report.
const VERDICT = {
  too_close:["Too close to call","The decision changes when we ask again. A person should review these before anyone gives a reason.","When asked again"],
  do_not_say:["Do not say it","The main reason does not hold up. Do not give it.","Why"],
  care:["Say it with care","One reason is not enough. Give these together.","Give these together"],
  say:["Say it","The main reason held up when we asked again.","Main reason"],
  waiting:["Not checked yet","Studio is checking these now. You can open one without waiting.",""],
  failed:["Not checked","Something went wrong with these.",""]
};
const QUESTIONS = [["moved","What moved the score?"],["flip","What would flip the decision?"],["checks","How was the reason checked?"],["second","Does another method agree?"]];
const TOOLS = [
  ["case","Explain a prediction","See which inputs moved one score."],
  ["what","What if?","Search for changes that give another result."],
  ["compare","Compare versions","See how two versions of a model treat the same case."],
  ["global","Global importance","See which details the model relies on overall."],
  ["bench","Quality benchmark","Measure how well an explanation method follows the model."],
  ["cohorts","Group outcomes","Compare decisions between groups of people."],
  ["library","My library","Open the work you saved."],
  ["models","Model inventory","See the models you have loaded."]
];
const pct = n => (100*n).toFixed(0)+"%";
const capital = s => s.charAt(0).toUpperCase()+s.slice(1);
const own = id => id==="decisions" || id==="tools";
let list, side, verdict, scrolled, typed, poll;
function forget() {
  clearTimeout(poll);
  list=side=verdict=typed=undefined; scrolled=0;
}
// The server draws the plots. Their sizes are set from here, so the page needs no inline styles.
function plot(html) {
  const t=document.createElement("template"), d=node("div",null,"oa");
  t.innerHTML=html.replaceAll(" style='"," data-size='");
  d.append(t.content);
  for (const el of d.querySelectorAll("[data-size]")) { el.style.cssText=el.dataset.size; el.removeAttribute("data-size"); }
  return d;
}
function begin() {
  clearTimeout(poll);
  cancel();
  controller=new AbortController();
  return epoch;
}
const problem = (stamp,e) => { if (stamp===epoch && e.name!=="AbortError") fail(e.message); };
function heading(title, intro, back, go) {
  const top=node("div",null,"top");
  $("path").replaceChildren();
  if (back) { const b=action("← "+back,go); b.className="back"; $("path").append(b); }
  const h=node("h1",title); h.tabIndex=-1;
  top.append(h);
  $("path").append(top);
  if (intro) $("path").append(node("p",intro,"under"));
  return top;
}
function tabs(label, entries, current, pick) {
  const d=node("div",null,"choices");
  d.setAttribute("role","group"); d.setAttribute("aria-label",label);
  for (const [key,text] of entries) {
    const b=action(text,()=>pick(key));
    b.setAttribute("aria-pressed",String(key===current));
    b.dataset.key=key;
    d.append(b);
  }
  return d;
}

async function showDecisions() {
  const stamp=begin(), info=workspace.decisions;
  if (!list) heading("Decisions",info.name+". Loading…");
  try {
    const found=await request("/v1/decisions");
    if (stamp!==epoch) return;
    list=found; drawList();
    window.scrollTo(0,scrolled);
    follow(stamp);
  } catch(e) { problem(stamp,e); }
}
function follow(stamp) {
  if (list.checked>=list.rows.length) return;
  poll=setTimeout(async()=>{
    try {
      const found=await request("/v1/decisions");
      if (stamp!==epoch) return;
      const changed=found.checked!==list.checked;
      list=found;
      if (changed) drawList(true);
      follow(stamp);
    } catch(e) { problem(stamp,e); }
  },2000);
}
const stateOf = r => r.verdict || "waiting";
function drawList(again) {
  const info=workspace.decisions, all=list.rows, limit=info.limit;
  // Keep the reader's place when a new verdict arrives.
  const at=document.activeElement, held=again && $("path").contains(at) ? (at.dataset.place ? "[data-place='"+at.dataset.place+"']" : at.dataset.key ? "[data-key='"+at.dataset.key+"']" : null) : null;
  const open=again && $("path").querySelector("details.more")?.open, box=$("path").querySelector(".rows")?.scrollTop;
  const seen=all.length<info.total ? all.length+" "+info.nouns+", picked at random from "+info.total.toLocaleString("en")+"." : all.length+" "+info.nouns+".";
  const progress=list.checked<all.length ? " Checked "+list.checked+" so far." : "";
  const top=heading("Decisions",info.name+". "+seen+progress+" The limit is a "+fmt(100*limit)+"% chance of "+info.outcome+".");
  const add=action("Check someone new",()=>showForm()); add.className="go"; add.id="new";
  top.append(add);
  const sides=[["above",info.above],["below",info.below]].map(([k,t])=>[k,t+" ("+all.filter(r=>r.over===(k==="above")).length+")"]);
  const mine=k=>all.filter(r=>r.over===(k==="above"));
  if (!side) side=mine("above").length ? "above" : "below";
  const rows=mine(side), groups=Object.keys(VERDICT).filter(v=>rows.some(r=>stateOf(r)===v));
  if (!groups.includes(verdict)) verdict=groups[0];
  const d=node("section",null,"box list");
  d.append(tabs("Decision",sides,side,k=>{ side=k; verdict=undefined; drawList(); focusKey(k); }));
  if (rows.length) {
    d.append(node("h2","Can you explain these "+rows.length+" decisions?"),
      tabs("Verdict",groups.map(v=>[v,VERDICT[v][0]+" ("+rows.filter(r=>stateOf(r)===v).length+")"]),verdict,k=>{ verdict=k; drawList(); focusKey(k); }),
      node("p",VERDICT[verdict][1],"why1"));
    const head=node("div",null,"hd");
    head.append(node("span"),node("span","Chance of "+info.outcome+" (dashed line: limit)"),node("span",VERDICT[verdict][2]));
    const body=node("div",null,"rows");
    for (const r of rows.filter(r=>stateOf(r)===verdict).sort((a,b)=>Math.abs(a.chance-limit)-Math.abs(b.chance-limit))) {
      const b=action("",()=>openOne({place:r.place})); b.className="rw"; b.dataset.place=r.place;
      const scale=node("span",null,"sc"), dot=node("i"), mark=node("s");
      dot.style.left=100*r.chance+"%"; mark.style.left=100*limit+"%"; scale.append(dot,mark); scale.setAttribute("aria-hidden","true");
      b.append(node("b",capital(info.noun)+" "+r.name),scale,node("span",pct(r.chance),"pc"),node("span",r.text,"tx"),node("span","Open","op"));
      body.append(b);
    }
    d.append(head,body);
    const more=node("details",null,"more"), inside=node("div");
    more.append(node("summary","Show a plot"),inside);
    more.ontoggle=()=>{ if (more.open && !inside.childElementCount) listPlots(inside); };
    d.append(more);
    if (open) more.open=true;
  } else d.append(node("p","No "+info.nouns+" had this decision."));
  $("path").append(d);
  if (box) d.querySelector(".rows").scrollTop=box;
  if (held) $("path").querySelector(held)?.focus({preventScroll:true});
}
const focusKey = k => $("path").querySelector("[data-key='"+k+"']")?.focus({preventScroll:true});
async function listPlots(place) {
  const stamp=epoch;
  if (list.checked<list.rows.length) { place.replaceChildren(node("p","The plots open when all "+list.rows.length+" "+workspace.decisions.nouns+" have been checked.")); return; }
  place.replaceChildren(node("p","Working it out…"));
  try {
    const {plots:found}=await request("/v1/decisions/plots/"+side);
    if (stamp!==epoch) return;
    const draw=i=>{
      place.replaceChildren(tabs("Plot",found.map((p,j)=>[String(j),p.name]),String(i),j=>{ draw(Number(j)); place.querySelector("[data-key='"+j+"']").focus(); }),node("p",found[i].text,"why1"),plot(found[i].html));
    };
    if (found.length) draw(0); else place.replaceChildren(node("p","There is nothing to draw."));
  } catch(e) { place.replaceChildren(); problem(stamp,e); }
}

async function openOne(one) {
  const isNew=!!one.values;
  if (!isNew) scrolled=window.scrollY;
  const stamp=begin(), info=workspace.decisions;
  const back=()=>isNew ? ["Change the details",()=>showForm()] : ["Decisions",showDecisions];
  const name=isNew ? "New "+info.noun : capital(info.noun)+" "+list.rows.find(r=>r.place===one.place).name;
  heading(name,null,...back()).firstChild.focus();
  window.scrollTo(0,0);
  const d=node("section",null,"box one");
  d.setAttribute("aria-live","polite");
  d.append(node("p","Checking this "+info.noun+"…"));
  $("path").append(d);
  const ask=part=>request("/v1/decisions/answer",{...one,part});
  try {
    const a=await ask("claim");
    if (stamp!==epoch) return;
    const card=node("div",null,"claim");
    card.append(node("p","Can you say “"+a.said+"”?"),node("p",a.says,"verd"),node("p",a.lead));
    d.replaceChildren(node("strong",a.decision,"dec"),node("p",a.facts,"why1"),card);
    d.removeAttribute("aria-live");
    const places={};
    for (const [part,question] of QUESTIONS) {
      const q=node("details",null,"q"), s=node("summary"), short=node("span",part==="moved" ? a.moved : "Working it out…"), inside=node("div",null,"qb");
      q.dataset.part=part;
      s.append(node("b",question),short); q.append(s,inside);
      inside.append(node("p","Working it out…"));
      places[part]=[q,short,inside]; d.append(q);
    }
    d.append(saveReport(one,name));
    for (const part of ["checks","moved","flip","second"]) {
      const [q,short,inside]=places[part];
      let got;
      try { got=await ask(part); }
      catch(e) {
        if (stamp!==epoch) return;
        got={summary:"This could not be worked out.",html:""};
      }
      if (stamp!==epoch) return;
      short.textContent=got.summary;
      q.classList.add("ready");
      if (got.html) inside.replaceChildren(plot(got.html));
      else inside.replaceChildren(node("p",got.summary));
    }
  } catch(e) {
    if (stamp===epoch) d.replaceChildren(node("p","This "+info.noun+" could not be checked."));
    problem(stamp,e);
  }
}
function saveReport(one, name) {
  const d=node("div",null,"act"), told=node("span"); told.setAttribute("role","status");
  const b=action("Save a report",async()=>{
    const stamp=epoch, file=name.toLowerCase().replace(/[^\p{L}\p{N}]+/gu,"-").replace(/^-|-$/g,"")+".html";
    b.disabled=true; told.textContent="Writing the report…"; fail("");
    try {
      const page=await request("/v1/decisions/report",one,null,"text");
      if (stamp!==epoch) return;
      const a=node("a");
      a.href=URL.createObjectURL(new Blob([page],{type:"text/html"}));
      a.download=file; a.click();
      setTimeout(()=>URL.revokeObjectURL(a.href),30000);
      told.textContent="Saved as "+file+". It holds the details of this "+workspace.decisions.noun+".";
    } catch(e) { if (stamp===epoch) told.textContent=""; problem(stamp,e); }
    b.disabled=false;
  },"saveReport");
  d.append(b,told);
  return d;
}

function showForm() {
  begin();
  const info=workspace.decisions, form=node("form",null,"box"), grid=node("div",null,"form"), columns=info.columns;
  heading("Check someone new","Fill in the details, then press Explain.","Decisions",showDecisions).firstChild.focus();
  window.scrollTo(0,0);
  const fields=columns.map(c=>{
    const label=node("label",c.label), el=inputFor(c);
    el.disabled=false; el.name=c.name; label.append(el); grid.append(label);
    return el;
  });
  if (typed) columns.forEach((c,i)=>{ if (c.name in typed) writeInput(c,fields[i],typed[c.name]); });
  const go=node("button","Explain","go"), row=node("div",null,"act");
  row.append(go);
  if (columns.every(c=>c.example)) row.append(action("Fill with typical values",()=>columns.forEach((c,i)=>writeInput(c,fields[i],c.example.typical)),"typical"));
  form.append(grid,row);
  form.onsubmit=e=>{
    e.preventDefault();
    typed=Object.fromEntries(columns.map((c,i)=>[c.name,readInput(c,fields[i])]));
    openOne({values:typed});
  };
  $("path").append(form);
}

function showTools() {
  begin();
  const info=workspace.decisions, d=node("section",null,"box");
  // The list already explains the decisions of its own model.
  const others=!info || workspace.models.some(m=>!info.models.some(([id,v])=>id===m.model_id && v===m.version));
  heading("More tools",info ? "For looking at the whole model." : "To see a list of decisions here, start Studio with your cases: serve_studio(decisions=explore_all(…)).");
  for (const [id,name,text] of TOOLS) {
    if (!others && (id==="case" || id==="what")) continue;
    const b=action("",()=>navigate(id)); b.className="tool"; b.dataset.tool=id;
    b.append(node("b",name),node("span",text));
    d.append(b);
  }
  $("path").append(d);
}
