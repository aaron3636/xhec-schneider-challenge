"use strict";
const roles={
 procurement:{name:"Procurement",icon:"↗",pages:[0,1],summary:"Compare purchase windows and see which materials drive cost."},
 sales:{name:"Sales",icon:"€",pages:[2,3],summary:"Set a target margin, test a customer offer and save a quote."},
 finance:{name:"Finance",icon:"▥",pages:[5,1],summary:"See the agreed quote price, unit economics and margin against target."},
 strategy:{name:"Marketing & Strategy",icon:"◎",pages:[3,4],summary:"Track regulatory milestones and prioritize markets for AirSeT."}
};
const workflowKey="switchgear-v2-workflow";
const emptyWorkflow=()=>({quotes:[],seen:{}});
function readWorkflow(){
 try{return JSON.parse(localStorage.getItem(workflowKey))||emptyWorkflow();}
 catch{return emptyWorkflow();}
}
const workflow={data:readWorkflow(),role:null,review:null,notice:null};
const persist=()=>localStorage.setItem(workflowKey,JSON.stringify(workflow.data));
const canEdit=role=>workflow.role===role;
const timestamp=()=>new Date().toISOString();
const stamp=value=>new Date(value).toLocaleString(undefined,{month:"short",day:"numeric",hour:"2-digit",minute:"2-digit"});
const pricingCosts=()=>[breakdown(state.product).at(-1),stressCost(state.product)];
const marginAt=(price,cost)=>(1-cost/price)*100;
const formatMargin=(price,cost)=>marginAt(price,cost).toFixed(2)+"%";
function showRoles(){
 workflow.role=null;
 sessionStorage.removeItem("switchgear-role");
 $("workspace").hidden=true;
 $("role-tools").hidden=true;
 $("role-picker").hidden=false;
 document.body.classList.add("choosing-role");
 $("role-picker").innerHTML=`<div class="welcome"><div class="welcome-intro"><p class="eyebrow">SWITCHGEAR DECISION DESK</p><h1>Choose your <em>workspace.</em></h1><p>Start with the decisions your team owns. Switch workspaces as the quote moves from sourcing to review.</p></div>
 <section class="role-grid" aria-label="Choose a role">${Object.entries(roles).map(([id,r])=>`<button class="role-card" data-role="${id}"><span class="role-icon" aria-hidden="true">${r.icon}</span><strong>${r.name}</strong><span class="role-summary">${r.summary}</span><span class="role-enter">Open workspace <span aria-hidden="true">↗</span></span></button>`).join("")}</section>
 <footer class="welcome-foot"><span>Schneider Electric × X-HEC · Group 3</span><span>Version 2 · Local model outputs</span></footer></div>`;
}
function enterRole(role){
 workflow.data=readWorkflow();
 workflow.role=role;
 document.body.classList.remove("choosing-role");
 workflow.notice=null;
 sessionStorage.setItem("switchgear-role",role);
 $("workspace").hidden=false;
 $("role-picker").hidden=true;
 $("role-tools").hidden=false;
 $("current-role").textContent=roles[role].name;
 refreshNotice();
 visitPage(roles[role].pages[0]);
}
function visitPage(page){
 state.page=page;
 render();
}
function refreshNotice(){
 const row=workflow.data.quotes[0];
 workflow.notice=workflow.role==="finance"&&row&&row.id!==workflow.data.seen.finance?row.id:null;
}
function renderNotice(){
 const notice=$("notice");
 notice.hidden=!workflow.notice;
 if(!workflow.notice)return;
 notice.innerHTML=`<div><strong>Sales saved a quote</strong><p class="compact">Review the quote price and modeled margin.</p></div><div class="notice-actions"><button class="primary" data-action="open-notice">Review quote</button><button class="secondary" data-action="dismiss-notice">Dismiss</button></div>`;
}
function saveQuotePanel(){
 return canEdit("sales")?`<div class="section-gap"><button class="primary" data-action="save-quote">Save quote</button><p class="compact muted" id="quote-feedback" role="status"></p></div>`:"";
}
function quoteOverview(){
 const price=Number(state.offer);
 const [cost,stress]=pricingCosts();
 const draft=price>0&&Number.isFinite(price)?{
  price,cost,stress,product:state.product,target:state.margin
 }:null;
 const choices=[...(draft?[{...draft,id:"current"}]:[]),...workflow.data.quotes];
 const selection=choices.find(row=>row.id===workflow.review)||choices[0];
 const heading=`<h2>Quote overview</h2><p class="sub">Selling price and modeled margins from Quote review.</p>`;
 if(!selection)return heading+`<article class="card empty-quote"><h3>Enter a customer offer to see its margin</h3><p class="sub">The price, modeled profit and Central and Stress margins will appear here.</p><button class="primary" data-action="open-quote">Open Quote review</button></article>`;
 const current=selection.id==="current";
 const metadata=[products[selection.product],selection.region,selection.units?`${selection.units} units`:null].filter(Boolean).join(" · ");
 const marginDetail=(scenario,c)=>`<tr><td>${scenario}</td><td>${eur(c)}</td><td>${eur(selection.price-c)}</td><td>${formatMargin(selection.price,c)}</td><td class="${selection.price>=Math.ceil(c/(1-selection.target/100)*100)/100?"down":"up"}">${selection.price>=Math.ceil(c/(1-selection.target/100)*100)/100?"Meets target":"Below target"}</td></tr>`;
 return heading+`<article class="card quote-overview-select"><label>Quote<select data-workflow data-key="review">${choices.map(row=>`<option value="${row.id}" ${row===selection?"selected":""}>${row.id==="current"?"Current offer":products[row.product]+" · "+stamp(row.created)}</option>`).join("")}</select></label><p class="muted compact">${metadata} · ${current?"Current Quote review input":"Saved Sales quote"}</p></article>
 <div class="grid section-gap">${metric("Selling price per unit",eur(selection.price),"","accent")}${metric("Central gross margin",formatMargin(selection.price,selection.cost))}${metric("Stress gross margin",formatMargin(selection.price,selection.stress))}</div>
 <article class="card"><h3>Margin at the proposed price</h3><p class="sub compact">Target gross margin · ${selection.target}%</p><div class="scroll"><table class="table"><thead><tr><th>Scenario</th><th>Cost per unit</th><th>Gross profit per unit</th><th>Gross margin</th><th>Target status</th></tr></thead><tbody>${marginDetail("Central",selection.cost)}${marginDetail("Stress",selection.stress)}</tbody></table></div></article>`;
}
function strategyPanel(){
 return `<article class="card"><h3>Market priorities</h3>${table(["Market","Signal","Commercial action"],[
 ["European Union","Binding · Jan 2026","Prioritize in-scope tenders. Confirm commissioning and exemptions."],
 ["California","Binding · Jan 2025","Screen covered configurations. Confirm state requirements before quoting."],
 ["Great Britain","Indicative · 2028–29","Qualify pilot accounts with an upcoming refresh. Track policy progress."]
 ])}</article>`;
}
function saveQuote(){
 const price=Number(state.offer);
 if(!Number.isFinite(price)||price<=0){$("quote-feedback").textContent="Enter a positive negotiated price.";return;}
 const [cost,stress]=pricingCosts();
 const row={id:crypto.randomUUID(),product:state.product,price,cost,stress,target:state.margin,created:timestamp()};
 workflow.data=readWorkflow();
 workflow.data.quotes.unshift(row);
 persist();
 $("quote-feedback").textContent="Saved to Quote overview · "+eur(price)+"/unit";
}
function startWorkflow(){
 $("role-picker").addEventListener("click",e=>{const card=e.target.closest("[data-role]");if(card)enterRole(card.dataset.role);});
 $("switch-role").addEventListener("click",showRoles);
 $("notice").addEventListener("click",e=>{
  const action=e.target.dataset.action;
  if(!action)return;
  const id=workflow.notice;
  workflow.data.seen[workflow.role]=id;
  workflow.notice=null;persist();
  if(action==="dismiss-notice"){renderNotice();return;}
  workflow.review=id;visitPage(5);
 });
 $("view").addEventListener("change",e=>{
  if(!e.target.hasAttribute("data-workflow"))return;
  const {key}=e.target.dataset,value=e.target.value;
  if(key==="review"){workflow.review=value;render();}
 });
 $("view").addEventListener("click",e=>{
  const action=e.target.dataset.action;
  if(action==="save-quote"&&canEdit("sales"))saveQuote();
  if(action==="open-quote")visitPage(2);
 });
 window.addEventListener("storage",e=>{if(e.key===workflowKey&&workflow.role){workflow.data=readWorkflow();refreshNotice();render();}});
 const role=sessionStorage.getItem("switchgear-role");
 if(roles[role])enterRole(role);else showRoles();
}
