"use strict";
const $ = id => document.getElementById(id);
const pages = {
  bench:["Quality benchmark","Evaluate ranking diagnostics across 2–8 rows. Use the same target and method for every row.","Run benchmark"],
  home:["Portfolio","See which models are registered and what needs attention."],
  library:["My library","Reopen a saved analysis or reuse a dataset. Only your own records are shown."],
  cohorts:["Group outcomes","Compare selection and error rates against observed outcomes at one decision threshold.","Compare groups"],
  case: ["Explain a prediction", "See which inputs moved the selected output and inspect the evidence behind the ranking.", "Run explanation"],
  compare: ["Compare versions", "Hold inputs, target and method constant to isolate differences in model behaviour.", "Compare versions"],
  what: ["What if?", "Search for alternative inputs within the model’s registered constraints.", "Find alternatives"],
  global: ["Global importance", "Measure how much predicted probabilities change when one column is shuffled.", "Analyse rows"],
  models: ["Model inventory", "Registered versions available to this workspace. Deployment administrators manage model registration."],
  monitor: ["Monitoring", "Recent reviews and alerts at the last refresh. Open Control Centre for full evidence, schedules and approvals."]
};
let storageEnabled=false;
// Set by servers that have accounts. The browser then sends a session cookie, not a token.
const signInPage = document.querySelector("meta[name=openassure-sign-in]")?.content;
const toSignIn = (reason="") => location.replace(signInPage+"?next=/studio"+reason);
// Set by a Studio that runs on the reader's own computer. The secret comes at the end of its link.
const ownPC = !!document.querySelector("meta[name=openassure-local]"), KEPT = "openassure-studio";
let token = "", workspace, page, model, report, controller, epoch = 0;
function node(tag, text, cls) {
  const n = document.createElement(tag);
  if (text != null) n.textContent = String(text);
  if (cls) n.className = cls;
  return n;
}
function panel(title) {
  const div = node("section", null, "box");
  div.append(node("h2", title));
  return div;
}
function line(parent, key, value) {
  const d = node("div", null, "line");
  d.append(node("span", key), node("strong", value));
  parent.append(d);
}
function stats(parent, entries) {
  const d = node("div", null, "stats");
  for (const [label, value] of entries) {
    const tile = node("div", label, "stat");
    tile.append(node("strong", value));
    d.append(tile);
  }
  parent.append(d);
}
const fmt = n => Number.isFinite(n) ? String(+n.toPrecision(5)) : "Unavailable";
const show = v => v == null ? "Not known" : typeof v === "number" ? fmt(v) : String(v);
const signed = n => (n > 0 ? "+" : "") + fmt(n);
const score = n => model.task === "classification" ? fmt(100*n)+"%" : fmt(n);
const nameOf = m => m.model_id+" · "+m.version;
const selected = () => model.targets[$("target").selectedIndex];
function options(id, items) {
  $(id).replaceChildren(...items.map((s,i) => new Option(String(s), String(i))));
}
function fail(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}
function clear() {
  $("printSummary").replaceChildren();
  $("draft").reset();
  $("composer").close();
  report = null;
  $("export").hidden = true;
  $("result").replaceChildren(node("p","Run the analysis to see results for the current inputs.","box"));
  fail("");
}
function cancel() {
  epoch++;
  controller?.abort();
  $("inputs").disabled = false;
  $("auth").querySelector("button").disabled = false;
  clear();
}
function logout() {
  cancel();
  token = "";
  storageEnabled=false; forget();
  workspace = model = null; draftRows=[];
  $("auth").reset();
  $("analysis").reset(); $("reportTitle").value=""; $("notes").value="";
  $("csv").value="";
  for (const id of ["fields","model","method","target","other","overview","path","preview","hint","user","tenant"]) $(id).replaceChildren();
  $("shell").hidden = true;
  $("login").hidden = !!signInPage || ownPC;
}
function closed() {
  logout();
  localStorage.removeItem(KEPT);
  $("closed").hidden = false;
}
function openLink() {
  const given = location.hash.slice(1);
  if (given) {
    localStorage.setItem(KEPT, given);
    history.replaceState(null, "", location.pathname);
  }
  token = localStorage.getItem(KEPT) || "";
  if (token) connect(); else closed();
}
$("exit").onclick = async () => {
  if (!signInPage) return logout();
  try {
    const response = await fetch("/auth/logout",{method:"POST",credentials:"same-origin"});
    if (!response.ok) throw Error();
    logout();
    toSignIn();
  } catch {
    fail("Could not sign out. Check your connection and try again.");
  }
};
window.addEventListener("pagehide",logout);
window.addEventListener("pageshow",e => { if (e.persisted && (signInPage || ownPC)) location.reload(); });
async function request(path, payload, verb, as="json") {
  const response = await fetch(path, {
    method: verb || (payload ? "POST" : "GET"), redirect:"error", cache:"no-store", credentials:signInPage ? "same-origin" : "omit",
    headers: {...(signInPage ? {} : {Authorization:"Bearer "+token}), ...(payload ? {"Content-Type":"application/json"} : {})},
    body:payload ? JSON.stringify(payload) : undefined, signal:controller.signal
  });
  if (response.status===401 && signInPage) toSignIn("&reason=expired");
  if (response.status===401 && ownPC) closed();
  if (!response.ok) throw Error(({401:"Token rejected or expired. Reconnect with a valid token.",403:"Your role does not permit this action.",409:"Storage limit reached. Remove an item before saving.",413:"This item exceeds the storage limit.",422:"Check input values, row count and feature names.",429:"Request limit reached. Try again later."})[response.status] || "Request failed (HTTP "+response.status+"). Check the model configuration and inputs.");
  return response[as]();
}
async function perform(action) {
  cancel();
  const stamp = epoch;
  controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 90000);
  $("inputs").disabled = $("auth").querySelector("button").disabled = true;
  try {
    const commit = await action();
    if (stamp === epoch) commit();
  } catch (e) {
    if (stamp !== epoch) return;
    clear();
    if (!workspace) token = "";
    if (ownPC && !workspace) $("closed").hidden = false;
    fail(e.name === "AbortError" ? "Request timed out. Retry with fewer rows." : e.message);
  } finally {
    clearTimeout(timer);
    if (stamp === epoch) $("inputs").disabled = $("auth").querySelector("button").disabled = false;
  }
}
const managed = () => workspace.edition==="enterprise";
function connect(refresh=false) {
  perform(async () => {
    const data = await request("/v1/control/overview");
    const shelf = data.scopes.includes("explain") ? await request("/v1/studio/items").catch(()=>null) : null;
    return () => {
      workspace = data; storageEnabled=!!shelf?.enabled;
      $("controlLink").hidden = $("monitorLink").hidden = !managed();
      $("toolNav").hidden = $("crumb").hidden = !managed();
      $("pathNav").hidden = managed(); $("decisionsLink").hidden = !data.decisions;
      forget();
      $("login").hidden = $("closed").hidden = true;
      $("shell").hidden = false;
      $("account").hidden = ownPC;
      $("tenant").textContent = data.tenant+" / Workspace";
      $("user").textContent = data.principal;
      options("model", data.models.map(nameOf));
      model = null;
      navigate(!managed() ? (data.decisions ? "decisions" : "tools") : refresh ? "monitor" : data.models.length && data.scopes.includes("explain") ? "case" : "models");
    };
  });
}
$("auth").onsubmit = e => {
  e.preventDefault();
  token = $("secret").value.trim();
  $("secret").value = "";
  connect();
};
const buttons = document.querySelectorAll("nav button");
buttons.forEach(b => b.onclick = () => navigate(b.dataset.page));
function navigate(next) {
  cancel();
  if ((page==="cohorts")!==(next==="cohorts") && model) {
    draftRows[page==="cohorts"?1:0]=$("csv").value;
    $("csv").value=draftRows[next==="cohorts"?1:0] || headerFor(next)+"\n";
    $("preview").textContent=""; $("file").value="";
  }
  page = next;
  clearTimeout(poll);
  $("path").replaceChildren();
  $("head").hidden = $("intro").hidden = own(page);
  if (page!=="decisions") window.scrollTo(0,0);
  buttons.forEach(b => b.setAttribute("aria-current", b.dataset.page === page || (b.dataset.page==="tools" && page!=="decisions") ? "page" : "false"));
  if (own(page)) {
    $("analysis").hidden=true; $("overview").replaceChildren();
    return page==="tools" ? showTools() : showDecisions();
  }
  const [title, intro, run] = pages[page];
  $("title").textContent = title;
  $("intro").textContent = intro;
  $("overview").replaceChildren();
  $("analysis").hidden = !run || !workspace.models.length;
  if(page==="home") portfolio();
  else if(page==="library") loadShelf();
  else if (page === "monitor") {
    const refresh = node("button","Refresh snapshot");
    refresh.onclick = () => connect(true);
    const reviews = panel("Recent reviews"), alerts = panel("Recent alerts");
    for (const r of workspace.recent_reviews) line(reviews,r.id+" · JS divergence "+fmt(r.distribution_jsd),r.decision || r.state);
    for (const a of workspace.recent_alerts) line(alerts,a.review_id+" · "+a.event,a.state);
    if (!workspace.recent_alerts.length) alerts.append("No recent alerts.");
    if (!workspace.recent_reviews.length) reviews.append("No recent reviews.");
    $("overview").append(reviews,alerts,refresh);
  } else if (!workspace.models.length) $("overview").append("No registered models in this workspace.");
  else if (page === "models") {
    workspace.models.forEach((m,i) => {
      const d = panel(nameOf(m));
      line(d,"Task",m.task);
      line(d,"Features",m.features.join(", "));
      line(d,"Methods",m.methods.join(", "));
      line(d,"Targets",m.targets.map(t=>JSON.stringify(t)).join(", "));
      line(d,"Global / alternatives",[m.global_importance,m.counterfactuals].map(x=>x?"Yes":"No").join(" / "));
      const open = node("button","Investigate →");
      open.onclick = () => { $("model").selectedIndex = i; navigate("case"); };
      d.append(open);
      $("overview").append(d);
    });
  } else {
    $("run").textContent = run;
    $("dataset").querySelectorAll("label")[2].firstChild.textContent=page==="bench"?"CSV · 2–8 data rows":"CSV with header · up to 200 rows";
    $("editorTitle").textContent = isTable() ? "Dataset" : "Case inputs";
    for (const [id,show] of Object.entries({otherLabel:page==="compare",scenario:page==="what",dataset:isTable(),fields:!isTable(),methodLabel:["case","compare","bench"].includes(page)})) {
      $(id).hidden = !show;
      $(id).querySelectorAll("input,select,textarea").forEach(el=>el.disabled=!show);
    }
    $("groupFields").hidden=page!=="cohorts"; $("cutoff").disabled=page!=="cohorts";
    configure();
  }
}
function candidates() {
  return workspace.models.filter(m=>m!==model && m.model_id===model.model_id && m.task===model.task &&
    JSON.stringify(m.features)===JSON.stringify(model.features) && m.targets.includes(selected()) &&
    m.methods.includes(model.methods[$("method").selectedIndex]));
}
const columnOf = f => model.columns?.find(c=>c.name===f) || {kind:"number",missing:false};
const inputs = () => [...$("fields").querySelectorAll("input,select")];
function inputFor(column) {
  const words=column.kind==="category", input=node(words?"select":"input");
  if (words) {
    // Starts blank so that a word is always the user's own choice.
    input.add(new Option("",""));
    column.choices.forEach((c,i)=>input.add(new Option(String(c),String(i))));
    if (column.missing) input.add(new Option("Not known","missing"));
  } else {
    input.type="number"; input.step="any";
    if (column.missing) input.placeholder="Not known";
  }
  input.required=words || !column.missing;
  input.disabled=isTable();
  return input;
}
const LONG = 10;
function filterInputs() {
  const text=$("find").value.trim().toLowerCase();
  [...$("fields").children].forEach((label,i)=>label.hidden=!model.features[i].toLowerCase().includes(text));
}
$("find").oninput = e => { e.stopPropagation(); filterInputs(); };
$("find").onkeydown = e => { if (e.key==="Enter") e.preventDefault(); };
// A box that needs a value must be visible, or the browser cannot point to it.
$("fields").addEventListener("invalid",()=>{ $("find").value=""; filterInputs(); },true);
function readInput(column, input) {
  if (column.kind!=="category") return input.value==="" ? null : input.valueAsNumber;
  return input.value==="missing" ? null : column.choices[Number(input.value)];
}
function writeInput(column, input, value) {
  if (column.kind!=="category") input.value=value ?? "";
  else input.value=value==null ? "missing" : String(column.choices.indexOf(value));
}
function splitRow(text) {
  const cells=[], pattern=/\s*(?:"((?:[^"]|"")*)"|([^",]*))\s*(,|$)/y;
  for (;;) {
    const match=pattern.exec(text);
    if (!match) throw Error("Check the quotes");
    cells.push(match[1]===undefined ? match[2].trim() : match[1].replaceAll('""','"'));
    if (!match[3]) return cells;
  }
}
const joinRow = values => values.map(v=>{
  const s=v==null ? "" : String(v);
  return /[",]|^\s|\s$/.test(s) ? '"'+s.replaceAll('"','""')+'"' : s;
}).join(",");
function readCell(f, text) {
  const column=columnOf(f);
  if (column.kind==="category") {
    const choice=column.choices.find(c=>String(c)===text);
    if (choice!==undefined) return choice;
  }
  if (text==="") {
    if (column.missing) return null;
    throw Error(f+" is empty");
  }
  if (column.kind==="category") throw Error(f+" does not accept “"+text.slice(0,40)+"”");
  if (!/^[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?$/i.test(text) || !Number.isFinite(Number(text))) throw Error(f+" needs a number");
  return Number(text);
}
function configure() {
  clear();
  const next = workspace.models[$("model").selectedIndex];
  if (model !== next) {
    model = next;
    options("target", model.targets.map(t=>JSON.stringify(t)));
    options("method", model.methods);
    $("fields").replaceChildren(...model.features.map(f=>{
      const label=node("label",f);
      label.append(inputFor(columnOf(f)));
      return label;
    }));
    $("find").value="";
    $("fields").classList.toggle("long",model.features.length>LONG);
    draftRows=[];
    $("csv").value = headerFor(page)+"\n";
    $("file").value = "";
    $("preview").textContent = "";
  }
  const examples=!!model.columns?.every(c=>c.example);
  $("sample").hidden=!examples;
  $("sample").textContent=isTable()?"Fill with made-up rows":"Fill with typical values";
  $("findLabel").hidden=isTable() || model.features.length<=LONG;
  options("other", candidates().map(nameOf));
  let reason = "";
  if (!workspace.scopes.includes("explain")) reason="Read-only access. An explain scope is required.";
  else if (page==="compare" && !candidates().length) reason="No compatible version for this target, method and feature order.";
  else if (page==="what" && !model.counterfactuals) reason="Select a classifier with registered constraints.";
  else if (isTable() && page!=="bench" && !model.global_importance) reason="Select a classifier to run this analysis.";
  $("hint").textContent = reason;
  $("run").disabled = !!reason;
  const guide=panel(reason ? "Analysis unavailable" : "Start with a "+(isTable()?"dataset":"case"));
  guide.classList.add("guide");
  guide.prepend(node("div",null,"art"));
  guide.append(node("p",reason || (isTable() ? "Enter a CSV with these exact columns. Use a representative sample for meaningful results." : "Enter the features in model units"+(examples?" or fill in typical values":"")+". Values are shared across analyses of this version.")));
  line(guide,"Task",model.task);
  line(guide,"Output",model.task==="classification"?"Target probability":"Native units");
  line(guide,"Features",model.features.join(", "));
  $("result").append(guide);
}
for (const id of ["model","method","target"]) $(id).onchange = configure;
$("analysis").oninput = clear;
function rows() {
  const text=$("csv").value;
  if (new TextEncoder().encode(text).length>131072) throw Error("CSV exceeds 128 KiB.");
  const [header,...lines] = text.trim().split(/\r?\n/);
  if (model.features.some(f=>/[",\r\n]/.test(f)) || header!==headerFor(page)) throw Error("Use the exact unquoted header in model order.");
  if(page==="bench" && lines.length>8)throw Error("Select up to eight rows for a benchmark.");
  if (lines.length<2 || lines.length>200) throw Error("Enter 2–200 data rows.");
  const parsed=lines.map((s,i)=>{
    const problem=reason=>Error("Row "+(i+2)+": "+reason+".");
    let cells,outcome,group,values;
    try { cells=splitRow(s); } catch(e) { throw problem(e.message); }
    if(page==="cohorts"){
      outcome=cells.pop(); group=cells.pop();
      if(!group || !["0","1"].includes(outcome))throw problem("invalid group or outcome");
    }
    if (cells.length!==model.features.length) throw problem("expected "+model.features.length+" columns");
    try { values=Object.fromEntries(model.features.map((f,j)=>[f,readCell(f,cells[j])])); } catch(e) { throw problem(e.message); }
    return page==="cohorts"?{values,group,outcome:Number(outcome)}:values;
  });
  if(page==="cohorts"){
    const counts=new Map();
    for(const row of parsed)counts.set(row.group,1+(counts.get(row.group)||0));
    if(counts.size<2 || counts.size>10 || Math.min(...counts.values())<5)throw Error("Use 2–10 groups with at least five rows in each.");
  }
  return parsed;
}
$("csv").oninput = () => {
  try { $("preview").textContent = rows().length+" valid rows · "+model.features.length+" columns"; }
  catch(e) { $("preview").textContent = e.message; }
};
$("file").onchange = async () => {
  const file=$("file").files[0], stamp=epoch, original=model;
  if(!file)return;
  $("csv").value="";
  $("preview").textContent="";
  if(file.size>131072)return fail("CSV exceeds 128 KiB.");
  try {
    const text=await file.text();
    if(stamp===epoch && model===original && $("file").files[0]===file && !$("csv").value){
      $("csv").value=text; $("csv").oninput();
    }
  } catch { if(stamp===epoch)fail("Could not read this file."); }
};
// Repeatable numbers from 0 up to 1, so the same button press gives the same rows.
const mix = (i,j) => { const n=Math.sin(i*12.9898+j*78.233)*43758.5453; return n-Math.floor(n); };
function madeUp(column,i,j) {
  const {low,high,whole,values}=column.example, share=mix(i+1,j+1), list=column.choices || values;
  if(list)return list[Math.floor(share*list.length)];
  if(low===undefined)return null;
  const value=low+share*(high-low);
  return whole ? Math.round(value) : Number(value.toPrecision(4));
}
$("sample").onclick = () => {
  clear();
  if(isTable()){
    $("file").value="";
    $("csv").value=[headerFor(page),...Array.from({length:page==="cohorts"?80:page==="bench"?6:24},(_,i)=>joinRow(model.features.map((f,j)=>madeUp(columnOf(f),i,j)))+(page==="cohorts"?","+ (i<40?"North":"South")+","+Number(Math.sin(i+1)>(i<40?0.1:0.5)):""))].join("\n");
    $("csv").oninput();
  } else inputs().forEach((el,i)=>{
    const column=columnOf(model.features[i]);
    writeInput(column,el,column.example.typical);
  });
};
function chart(parent, entries, unsigned=false, limit=Infinity) {
  // Rows past the limit stay in the page so that a printed report has them all.
  const rest=[];
  const max = Math.max(...entries.map(([,v])=>Math.abs(v))) || 1;
  for (const [i,[label,v]] of entries.entries()) {
    line(parent,label,unsigned?fmt(v):signed(v));
    const row=parent.lastElementChild;
    const bar=node("div",null,"bar"), p=node("progress",null,unsigned?"full":v<0?"neg":"");
    p.max=max; p.value=Math.abs(v);
    p.setAttribute("aria-label",label+" magnitude "+fmt(p.value));
    bar.append(p); parent.append(bar);
    if (i>=limit) rest.push(row,bar);
  }
  if (!rest.length) return;
  rest.forEach(el=>el.classList.add("extra"));
  const all=action("Show all "+entries.length+" features",()=>{
    rest.forEach(el=>el.classList.remove("extra"));
    rest[0].tabIndex=-1; rest[0].focus();
    all.remove();
  });
  all.classList.add("showAll");
  parent.append(all);
}
function interactionMap(d, r) {
  const features = Object.keys(r.attribution.values);
  const figure = node("figure");
  const svg = document.createElementNS("http://www.w3.org/2000/svg","svg");
  svg.setAttribute("viewBox","0 0 360 270");
  svg.setAttribute("role","img");
  svg.setAttribute("aria-label","Pair strengths by feature number. Exact values and communities follow.");
  const draw = (tag, attributes, label) => {
    const element = document.createElementNS(svg.namespaceURI,tag);
    for (const [k,v] of Object.entries(attributes)) element.setAttribute(k,String(v));
    if (label) element.textContent=label;
    svg.append(element);
  };
  const positions = new Map(features.map((f,i)=>{
    const angle = 2*Math.PI*i/features.length-Math.PI/2;
    return [f,[180+125*Math.cos(angle),135+103*Math.sin(angle)]];
  }));
  const max = Math.max(...r.interactions.map(p=>Math.abs(p.strength)));
  for (const pair of r.interactions) {
    if (!pair.strength) continue;
    const [x1,y1]=positions.get(pair.left), [x2,y2]=positions.get(pair.right);
    draw("line",{x1,y1,x2,y2,stroke:pair.strength>0?"#098577":"#bb522b",
      "stroke-width":1+8*Math.abs(pair.strength)/max,"stroke-dasharray":pair.strength>0?"none":"6 4"});
  }
  features.forEach((feature,i)=>{
    const [cx,cy]=positions.get(feature);
    draw("circle",{cx,cy,r:17,fill:"#193b59"});
    draw("text",{x:cx,y:cy+5,"text-anchor":"middle",fill:"white"},String(i+1));
  });
  figure.append(svg,node("figcaption",features.map((f,i)=>(i+1)+" · "+f).join("   /   ")));
  d.append(figure,node("p","Thicker lines indicate larger interactions. Solid lines are positive, dashed lines negative. These links describe the model, not real-world relationships."));
}
function local(r) {
  const a=r.attribution, d=panel("Prediction breakdown"); d.classList.add("prediction");
  stats(d,[["Prediction",score(r.model.prediction)],["Baseline",a.baseline==null?"Unavailable":score(a.baseline)],["Leading feature",a.summary[0]?.contribution?a.summary[0].feature:"None"]]);
  d.append(node("h3","Feature contributions"),node("p",a.method.replaceAll("_"," ")+" · Negative effects extend left, positive effects right. Bar lengths are relative to the largest effect."));
  chart(d,a.summary.map(f=>[f.feature,f.contribution]),false,LONG);
  const lead=a.summary[0];
  if(lead?.contribution) d.append(node("p",lead.feature+" has the largest absolute contribution, accounting for "+fmt(lead.magnitude_share_pct)+"% of total contribution magnitude. This is not a percentage of prediction accuracy."));
  if(a.method.toLowerCase().includes("lime")) d.append(node("p","LIME weights describe a local approximation. They may not sum to the prediction."));
  if(a.fidelity!=null)line(d,"Local fit",fmt(a.fidelity));
  if(r.interactions?.length){
    d.append(node("h3","Pair interactions"));
    interactionMap(d,r);
    for(const pair of r.interactions)line(d,pair.left+" × "+pair.right,signed(pair.strength));
    r.communities?.forEach((group,i)=>line(d,"Community "+(i+1),group.join(", ")));
  }
  if(r.assurance?.metrics){
    d.append(node("h3","Ranking diagnostics"),node("p","These checks measure explanation behaviour. They do not establish predictive accuracy."));
    for (const [k,m] of Object.entries(r.assurance.metrics)) line(d,k.replaceAll("_"," "),m.status+" · "+fmt(m.value));
  }
  return d;
}
function compare([a,b],other) {
  const d=panel("Version comparison");
  stats(d,[[model.version,score(a.model.prediction)],[other.version,score(b.model.prediction)],["Output change",model.task==="classification"?signed(100*(b.model.prediction-a.model.prediction))+" pp":signed(b.model.prediction-a.model.prediction)]]);
  d.append(node("p",(model.task==="classification"?"Output change is in percentage points. ":"")+"Changes use "+other.version+" minus "+model.version+" in "+a.model.output_scale+" units. Different backgrounds can also change attributions."));
  line(d,"Baseline",fmt(a.attribution.baseline)+" → "+fmt(b.attribution.baseline));
  for(const f of model.features)line(d,f,fmt(a.attribution.values[f])+" → "+fmt(b.attribution.values[f]));
  d.append(node("h3","Change in feature contributions"));
  chart(d,model.features.map(f=>[f,b.attribution.values[f]-a.attribution.values[f]]));
  return d;
}
function alternatives(r) {
  const d=panel("Constrained alternatives");
  stats(d,[["Original",score(r.original_score)],["Threshold",score(r.threshold)],["Found",r.alternatives.length]]);
  if(!r.alternatives.length)d.append(node("p","Search ended with status "+r.status+". A limited search cannot prove that no alternative exists."));
  r.alternatives.forEach((a,i)=>{
    d.append(node("h3","Option "+(i+1)+" · "+score(a.target_score)));
    for(const f of model.features)if(a.values[f]!==r.original[f])line(d,f,show(r.original[f])+" → "+show(a.values[f]));
    line(d,"Edit cost",fmt(a.edit_cost));
  });
  d.append(node("p",r.message));
  return d;
}
function globalView(r){
  const d=panel("Permutation sensitivity");
  d.append(node("p",r.samples+" rows · Mean absolute probability change after shuffling each feature independently. Correlated features can distort this measure."));
  chart(d,Object.entries(r.importance),true,LONG);
  return d;
}
$("analysis").onsubmit=e=>{
  e.preventDefault();
  if($("run").disabled || $("inputs").disabled)return;
  perform(async()=>{
    $("result").replaceChildren(node("p","Computing results…","box"));
    const target=selected(), method=model.methods[$("method").selectedIndex];
    const fields=inputs(), values=Object.fromEntries(model.features.map((f,i)=>[f,readInput(columnOf(f),fields[i])]));
    const call=(m,action,body)=>request("/v1/models/"+encodeURIComponent(m.model_id)+"/"+encodeURIComponent(m.version)+"/"+action,{target,...body});
    const explain=m=>call(m,"explain",{values,method,audit:true});
    const other=candidates()[$("other").selectedIndex];
    let data;
    if(page==="bench"){
      const batch=rows(), stamp=epoch, records=[];
      for(const [i,values] of batch.entries()){
        if(stamp!==epoch)throw Error("Cancelled");
        $("result").replaceChildren(node("p","Evaluating row "+(i+1)+" of "+batch.length+"…","box"));
        const result=await call(model,"explain",{values,method,audit:true});
        records.push({row:i+1,report_id:result.report_id,prediction:result.model.prediction,metrics:result.assurance.metrics});
      }
      data={records,method,target};
    }
    else if(page==="cohorts")data=await call(model,"cohorts",{rows:rows(),threshold:$("cutoff").valueAsNumber});
    else if(isTable())data=await call(model,"global",{rows:rows(),repeats:5});
    else if(page==="what"){
      const threshold=$("threshold").valueAsNumber;
      if(!(threshold>0 && threshold<1))throw Error("Threshold must be strictly between 0 and 1.");
      data=await call(model,"counterfactual",{values,threshold,direction:$("direction").value});
    } else data=page==="case"?await explain(model):await Promise.all([explain(model),explain(other)]);
    return ()=>{
      const d=page==="case"?local(data):page==="compare"?compare(data,other):page==="what"?alternatives(data):page==="bench"?benchmark(data):page==="cohorts"?groupView(data):globalView(data);
      d.prepend(node("small",nameOf(model)+" · Target "+JSON.stringify(target)));
      d.append(node("p","Model behaviour only. These results do not establish causation or guarantee outcomes."));
      report={analysis:page,model:model.model_id,version:model.version,target,created_at:new Date().toISOString(),result:data};
      if(page==="compare")report.compared_version=other.version;
      if(page==="case" || page==="compare")report.inputs=values;
      const details=node("details");
      details.append(node("summary","Inspect report JSON"),node("pre",JSON.stringify(report,null,2)));
      d.append(node("p","JSON downloads may contain input data. Store them securely."),details);
      if (storageEnabled && (page==="case" || (page==="global" && workspace.scopes.includes("ingest"))))
        d.append(saveForm(page==="case"?{values,target,method,audit:true}:{rows:rows(),target,repeats:5}));
      if(page==="case")sections(d);
      $("result").replaceChildren(d);
      $("export").hidden=false;
    };
  });
};
$("print").onclick=()=>{
  if(!$("reportTitle").value)$("reportTitle").value=pages[page][0]+" · "+nameOf(model);
  $("include").parentElement.hidden=!report.inputs;
  $("composer").showModal();
};
$("dismiss").onclick=()=>$("composer").close();
$("draft").onsubmit=e=>{
  e.preventDefault();
  const intro=$("printSummary");
  intro.replaceChildren(node("h1",$("reportTitle").value),node("p",report.created_at),node("div",$("notes").value));
  if($("include").checked && report.inputs)for(const [k,v] of Object.entries(report.inputs))line(intro,k,v ?? "Not known");
  $("composer").close();
  $("analysis").before(intro);
  intro.hidden=false; window.print(); intro.hidden=true;
};
$("save").onclick=()=>{
  if(!report)return;
  const a=node("a");
  a.href=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:"application/json"}));
  a.download="openassure-"+page+".json";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),30000);
};

let draftRows=[];
function isTable(){return page==="global" || page==="cohorts" || page==="bench"}
function headerFor(view){return model.features.join(",")+(view==="cohorts"?",group,outcome":"")}
function action(text,fn,id){
  const button=node("button",text);
  button.type="button";
  if(id)button.id=id;
  button.onclick=fn;
  return button;
}
function portfolio(){
  const d=panel("Operational snapshot"), q=workspace.queues;
  const models=workspace.models, reviews=workspace.recent_reviews || [];
  const counts=[["Distinct models",new Set(models.map(m=>m.model_id)).size],["Versions",models.length]];
  if(managed())counts.push(["Reviews waiting",q.jobs.pending],["Alerts waiting",q.alerts.pending],["Schedules on",q.schedules.enabled]);
  stats(d,counts);
  const groups=node("div",null,managed()?"split":null);
  const review=panel("Review decisions");
  if(reviews.length)review.append(decisionRing(reviews));else review.append("No reviews yet.");
  for(const r of reviews){
    const entry=node("div",null,"line");
    const badge=node("b",r.decision||r.state,"badge");
    badge.dataset.state=r.decision;
    entry.append(node("strong",r.id),badge);
    review.append(entry);
  }
  review.append(action("View monitoring →",()=>navigate("monitor")));
  const list=panel("Deployed versions");
  for(const [i,m] of models.entries()){
    const tile=action(nameOf(m),()=>{$("model").selectedIndex=i;navigate("case")});
    tile.className="tile";
    tile.append(node("span",m.task+"  ·  "+m.features.length+" features ↗"));
    list.append(tile);
  }
  if(!models.length)list.append("No registered versions.");
  if(managed())groups.append(review);
  groups.append(list);
  const access=panel("Workspace access");
  line(access,"Signed in as",workspace.principal);
  line(access,"Permissions",workspace.scopes.join(", "));
  if(managed())line(access,"Operations storage",workspace.storage_backend);
  line(access,"Personal library",storageEnabled?"Enabled":"Unavailable");
  $("overview").append(d,groups,access);
}
function groupView(r){
  const d=panel("Group outcomes");
  const pct=x=>x==null?"Undefined":fmt(x*100)+"%";
  const gap=x=>x==null?"Undefined":fmt(x*100)+" pp";
  stats(d,[["Selection gap",gap(r.gaps.selection_rate)],["True positive gap",gap(r.gaps.true_positive_rate)],["False positive gap",gap(r.gaps.false_positive_rate)]]);
  d.append(node("p","Gaps are the largest minus the smallest observed rate in percentage points. A missing denominator makes a gap undefined. Threshold "+pct(r.threshold)+"."));
  for(const g of r.groups){
    d.append(node("h3",g.group+" · "+g.count+" rows"));
    if(g.small_sample)d.append(node("p","Small group. Estimates may be unstable."));
    line(d,"Selected",g.selected+" / "+g.count+" · "+pct(g.selection_rate));
    line(d,"True positive rate",pct(g.true_positive_rate));
    line(d,"False positive rate",pct(g.false_positive_rate));
    line(d,"False positives / negatives",g.false_positives+" / "+g.false_negatives);
  }
  d.append(node("p",r.limitations[0]));
  return d;
}
function saveForm(data){
  const isCase=page==="case", box=node("section",null,"archive"), title=node("input"), note=node("textarea");
  title.maxLength=96; title.id="itemTitle"; note.id="itemNote"; note.maxLength=1200;
  const a=node("label","Title"), b=node("label","Notes (optional)");
  a.append(title); b.append(note);
  const feedback=node("p");feedback.setAttribute("role","status");
  const payload={model_id:model.model_id,version:model.version,data};
  const save=action(isCase?"Save case":"Save dataset",async()=>{
    if(!title.value.trim()){feedback.textContent="Enter a title.";title.focus();return}
    const stamp=epoch;
    save.disabled=true;
    try{
      await request("/v1/studio/"+(isCase?"cases":"datasets"),{...payload,title:title.value.trim(),note:note.value});
      if(stamp!==epoch)return;
      box.replaceChildren(node("strong","Saved to My library"),action("Open library →",()=>navigate("library")));
    }catch(e){if(stamp===epoch){feedback.textContent=e.message;save.disabled=false}}
  },"archive");
  box.oninput=e=>e.stopPropagation();
  box.onkeydown=e=>{if(e.key==="Enter" && e.target===title){e.preventDefault();save.click()}};
  box.append(node("h3","Keep in My library"),node("p",isCase?"Saving runs the model again and stores the resulting snapshot, inputs and notes. Results can vary.":"Saves the submitted rows and notes to server storage."),a,b,save,feedback);
  return box;
}
function loadShelf(){
  if(!storageEnabled){
    $("overview").append(node("p","Personal storage requires read and explain access and a configured Studio database.","box"));return;
  }
  $("overview").replaceChildren(node("p","Loading saved records…","box"));
  perform(async()=>{
    const {items}=await request("/v1/studio/items");
    return ()=>{
      const d=panel("Saved work · "+items.length);
      const search=node("input");search.type="search";search.placeholder="Filter by title, type or model";search.setAttribute("aria-label","Search library");
      const list=node("div");
      function render(){
        list.replaceChildren();
        for(const item of items){
          if(![item.title,item.kind,nameOf(item)].join(" ").toLowerCase().includes(search.value.toLowerCase()))continue;
          const tile=action(item.title,()=>openItem(item.id));
          tile.className="tile";
          tile.append(node("span",item.kind+" / "+nameOf(item)+" / "+new Date(item.created*1000).toLocaleString()));
          list.append(tile);
        }
        if(!list.childElementCount)list.append(node("p",items.length?"No matching records.":"Save a case after running a prediction or a dataset after global analysis."));
      }
      search.oninput=render; render();
      d.append(search,list);
      $("overview").replaceChildren(d);
    };
  });
}
function openItem(id){
  perform(async()=>{
    const path="/v1/studio/items/"+encodeURIComponent(id);
    const item=await request(path);
    return ()=>{
      const d=panel(item.title);
      d.append(node("small",item.kind+" / "+nameOf(item)),node("p",item.note));
      const i=workspace.models.findIndex(m=>m.model_id===item.model_id && m.version===item.version);
      const m=workspace.models[i], isCase=item.kind==="case";
      const row=isCase?item.data.values:item.data.rows[0];
      const valid=m && m.targets.includes(item.data.target) && (!isCase || m.methods.includes(item.data.method)) &&
        m.features.length===Object.keys(row).length && m.features.every(f=>Object.hasOwn(row,f));
      if(valid)d.append(action(isCase?"Reuse inputs":"Load dataset",()=>{
        $("model").selectedIndex=i;
        navigate(isCase?"case":"global");
        $("target").selectedIndex=m.targets.indexOf(item.data.target);
        if(isCase){
          $("method").selectedIndex=m.methods.indexOf(item.data.method);
          inputs().forEach((el,j)=>writeInput(columnOf(m.features[j]),el,row[m.features[j]]));
        }else{
          $("csv").value=[headerFor(page),...item.data.rows.map(r=>joinRow(m.features.map(f=>r[f])))].join("\n");
          $("csv").oninput();
        }
        configure();
      },"reuse"));
      else d.append(node("p","This version or schema is no longer available."));
      d.append(action("Back to library",loadShelf),action("Delete record",()=>{
        if(!confirm("Permanently delete this saved record?"))return;
        perform(async()=>{await request(path,null,"DELETE");return loadShelf});
      },"remove"));
      if(isCase){
        const r=item.result;
        d.append(node("h3","Saved prediction · "+fmt(r.model.prediction)+" "+r.model.output_scale));
        chart(d,r.attribution.summary.map(f=>[f.feature,f.contribution]),false,LONG);
        line(d,"Report ID",r.report_id);
      }else line(d,"Saved rows",item.data.rows.length);
      const details=node("details");
      details.append(node("summary","Saved data and evidence"),node("pre",JSON.stringify(item,null,2)));
      d.append(details);
      $("overview").replaceChildren(d);
    };
  });
}
function sections(d){
  const controls=node("div",null,"segments");
  const tabs=[], panels=[];
  let current;
  function activate(index){
    tabs.forEach((b,i)=>b.setAttribute("aria-pressed",String(i===index)));
    panels.forEach((el,i)=>el.hidden=i!==index);
  }
  function add(label,id){
    const index=tabs.length, b=action(label,()=>activate(index),id);
    current=node("div",null,"sectionBody");
    tabs.push(b);panels.push(current);
    controls.append(b);d.append(current);
  }
  const initial=Array.from(d.children).slice(3);
  d.append(controls);
  for(const child of initial){
    if(child.tagName==="H3"){
      if(child.textContent==="Feature contributions")add("Drivers","drivers");
      if(child.textContent==="Pair interactions")add("Interactions","pairs");
      if(child.textContent==="Ranking diagnostics")add("Quality","quality");
    }
    if(child.classList.contains("archive"))add("Save case","keep");
    if(current)current.append(child);
  }
  activate(0);
}
function benchmark(data){
  const d=panel("Ranking benchmark");
  d.append(node("p",data.records.length+" rows · "+data.method+" · Averages use only measured values. Coverage shows how many rows support each average."));
  for(const key of new Set(data.records.flatMap(r=>Object.keys(r.metrics)))){
    const metrics=data.records.map(r=>r.metrics[key]).filter(m=>m?.status==="measured" && Number.isFinite(m.value));
    const mean=metrics.length?fmt(metrics.reduce((sum,m)=>sum+m.value/metrics.length,0)):"Unavailable";
    line(d,key.replaceAll("_"," "),mean+" · "+metrics.length+"/"+data.records.length);
  }
  d.append(node("h3","Individual outputs"));
  for(const row of data.records)line(d,"Row "+row.row,score(row.prediction));
  d.append(node("p","Replay error measures whether the prediction can be reproduced. Deletion and insertion compare the feature ordering against a reference ordering. These diagnostics do not measure predictive accuracy."));
  return d;
}
function decisionRing(reviews){
  const view=node("div",null,"distribution"), labels=node("div");
  const ns="http://www.w3.org/2000/svg", svg=document.createElementNS(ns,"svg");
  svg.setAttribute("viewBox","0 0 150 150");
  svg.setAttribute("aria-hidden","true");
  const add=(tag,props,label)=>{
    const el=document.createElementNS(ns,tag);
    for(const [key,val] of Object.entries(props))el.setAttribute(key,val);
    if(label!=null)el.textContent=label;
    svg.append(el);
  };
  const colors={pass:"#158878",fail:"#c35438",blocked:"#e2ac49",pending:"#80929c"};
  const counts={pass:0,fail:0,blocked:0,pending:0};
  for(const r of reviews)counts[["pass","fail","blocked"].includes(r.decision)?r.decision:"pending"]++;
  let offset=0;
  for(const [label,n] of Object.entries(counts)){
    if(!n && label==="pending")continue;
    const share=100*n/reviews.length;
    if(n)add("circle",{cx:75,cy:75,r:59,fill:"none",stroke:colors[label],"stroke-width":17,pathLength:100,
      "stroke-dasharray":Math.max(share-.7,0)+" 100","stroke-dashoffset":-offset,transform:"rotate(-90 75 75)"});
    offset+=share;
    const row=node("div",null,"line");
    row.dataset.state=label;
    row.append(node("span",label==="pending"?"No decision":label),node("strong",n));
    labels.append(row);
  }
  add("text",{x:75,y:78,"text-anchor":"middle","font-size":32,"font-weight":650,fill:"#163843"},reviews.length);
  add("text",{x:75,y:96,"text-anchor":"middle","font-size":12,fill:"#536876"},"recent jobs");
  view.append(svg,labels);
  return view;
}
if (signInPage) connect();
else if (ownPC) {
  window.addEventListener("hashchange",()=>location.reload());
  openLink();
}
