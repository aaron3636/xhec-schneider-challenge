"use strict";
const receivedModel=window.receivedModel;
const products=["RM6 NE-IQI","RM AirSeT IIQ"];
const materials=["Copper","Carbon steel","Stainless steel","Plastics","Aluminium","Galvanised steel"]
 .map(name=>[name]);
const state={page:0,horizon:3,product:0,margin:82,offer:"",stress:0,market:"France",years:40, negotiation:0, materials:materials.map(row=>row[0])};
const names=["Purchasing","Cost outlook","Quote review","AirSeT adoption","Evidence & assumptions","Quote overview"];
const money=new Intl.NumberFormat("en-IE",{style:"currency",currency:"EUR"});
const eur=n=>money.format(n);
const signed=n=>n===0?"€0.00":(n<0?"−":"+")+eur(Math.abs(n));
const trend=n=>n===0?"":n<0?"down":"up";
const $=id=>document.getElementById(id);
const horizons=[3,6,9];
const liveCase=(h=state.horizon)=>receivedModel.cases[
 `${$("basis").selectedIndex?"month":"quarter"}:${h}:${$("factory").selectedIndex?"flat5":"inflation"}`
];
const exposure=(row,p)=>receivedModel.exposures[materials.indexOf(row)][p];
const pct=(row,h)=>liveCase(h).pct[materials.indexOf(row)];
const materialImpact=(row,p,h)=>exposure(row,p)*pct(row,h)/100;
const breakdown=(product)=>liveCase().components[product];
const quote=(cost)=>Math.ceil(cost/(1-state.margin/100)*100)/100;
const stressNames=["Copper-only stress","All-material upper stress"];
const stressCost=(product,scenario=state.stress)=>liveCase()[scenario?"upper":"copper"][product];
const metric=(label,value,detail="",cls="")=>`<article class="card metric ${cls}"><span class="muted compact">${label}</span><strong class="value">${value}</strong>${detail}</article>`;
const table=(head,rows)=>`<div class="scroll"><table class="table"><thead><tr>${head.map(h=>`<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(c=>c.startsWith("<td")?c:`<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
const options=(items,value)=>items.map((item,i)=>`<option value="${i}" ${i===value?"selected":""}>${item}</option>`).join("");
const product=()=>`<label>Product<select data-key="product">${options(products,state.product)}</select></label>`;
const note=(label,body)=>`<details><summary>${label}</summary><p class="muted compact">${body}</p></details>`;
function purchasingChart(){
 const colors=["#244fa3","#087747","#ad6500","#8755a0","#087c8d","#a33758"];
 const rows=materials.map((row,i)=>({name:row[0],color:colors[i],points:horizons.map(h=>materialImpact(row,state.product,h))}))
  .filter(row=>state.materials.includes(row.name));
 if(!rows.length)return '<p class="sub">Select at least one material.</p>';
 const values=rows.flatMap(row=>row.points),low=Math.min(0,...values),high=Math.max(1,...values);
 const x=i=>78+i*258,y=value=>159-(value-low)/(high-low)*136;
 const traces=rows.map(row=>`<polyline points="${row.points.map((n,i)=>x(i)+","+y(n)).join(" ")}" fill="none" stroke="${row.color}" stroke-width="2.5"/>${row.points.map((n,i)=>`<circle cx="${x(i)}" cy="${y(n)}" r="4.5" fill="${row.color}"><title>${row.name} · ${horizons[i]}m · ${signed(n)}/unit</title></circle>`).join("")}`).join("");
 return `<svg class="purchase-chart" viewBox="0 0 640 190" role="img" aria-label="Material cost change by horizon. Exact values are in the comparison table.">
 <line x1="64" x2="608" y1="${y(0)}" y2="${y(0)}" stroke="#95a89e" stroke-dasharray="4 3"/><text x="12" y="${y(0)+4}">€0</text>
 ${traces}${horizons.map((h,i)=>`<text x="${x(i)}" y="183" text-anchor="middle">${h}m</text>`).join("")}</svg>
 <div class="chart-legend">${rows.map(row=>`<span><i style="background:${row.color}"></i>${row.name}</span>`).join("")}</div>`;
}
function purchasing(){
 const p=state.product;
 const rows=materials.map(row=>({row,moves:horizons.map(h=>materialImpact(row,p,h))})).sort((a,b)=>Math.max(...b.moves.map(Math.abs))-Math.max(...a.moves.map(Math.abs)));
 return `<div class="page-bar"><div><h2>Material purchasing</h2><p class="sub">Cost change versus base · EUR per unit</p></div>${product()}</div>
 <article class="card data-surface">${table(["Material",...horizons.map(h=>h+" months"),"Lowest modeled cost"],rows.map(({row,moves})=>{
 const low=Math.min(...moves);
 return [`<details class="material-detail"><summary>${row[0]}</summary><dl>${products.map((name,i)=>`<div><dt>${name} exposure</dt><dd>${eur(exposure(row,i))}/unit</dd></div>`).join("")}</dl><p>Local model forecast · ${horizons.map(h=>`${h}m ${pct(row,h).toFixed(1)}%`).join(" · ")}</p></details>`,...moves.map(n=>`<td class="${trend(n)} ${n===low&&exposure(row,p)?"best":""}">${exposure(row,p)?signed(n):"—"}</td>`),exposure(row,p)?horizons[moves.indexOf(low)]+" months":"No modeled exposure"];
 }))}${note("How to read this table","Changes are in EUR per unit versus the material cost base. Compare supplier validity, lead times and inventory cost before changing purchase timing.")}</article>
 <details class="card section-gap"><summary>Material impact by purchasing window</summary><div class="material-checks">${materials.map(([name])=>`<label><input type="checkbox" data-material="${name}" ${state.materials.includes(name)?"checked":""}>${name}</label>`).join("")}</div><div id="purchasing-chart">${purchasingChart()}</div></details>`;
}
function outlook(){
 const data=products.map((_,p)=>breakdown(p));
 const naive=liveCase().naive;
 const impacts=Object.entries(liveCase().impacts);
 const scale=Math.max(...naive,...data.map(row=>row.at(-1)));
 const fields=["Materials","Packaging","Process and electricity","Direct labour","Direct cost subtotal","Overhead","Total unit cost"];
 return `<h2>Manufacturing cost outlook</h2><p class="sub">Modeled EUR per unit · ${liveCase().targetMonths.join(", ")}</p>
 <div class="split"><article class="card"><h3>Compare the cost of one unit</h3><div class="chart-legend"><span><i></i>Selected forecast</span><span><i class="naive"></i>Naive</span></div><div class="plot">${products.map((name,p)=>`<div><strong>${name}</strong>${[data[p].at(-1),naive[p]].map((cost,i)=>`<div class="cost-bar-row"><div class="bar"><i class="${i?"naive":""}" style="width:${cost/scale*100}%"></i></div><span>${eur(cost)}</span></div>`).join("")}</div>`).join("")}</div></article>
 <article class="card accent"><h3>Largest material driver</h3><div class="plot">${products.map((name,p)=>{const [driver,values]=impacts.reduce((a,b)=>Math.abs(b[1][p])>Math.abs(a[1][p])?b:a);return `<div>${name} · ${driver}<br><strong class="${trend(values[p])}">${signed(values[p])}/unit</strong></div>`;}).join("")}</div></article></div>
 <article class="card section-gap"><h3>Material impact vs base</h3>${table(["Material",...products],impacts.map(([name,values])=>[name,...values.map(impact=>`<td class="${trend(impact)}">${signed(impact)}</td>`)]))}</article>
 <article class="card section-gap"><h3>Manufacturing cost breakdown</h3>${table(["Cost component",...products],fields.map((name,i)=>[name,...data.map(row=>eur(row[i]))]))}${note("Cost assumptions","Material forecasts move the modeled BOM exposures. Packaging, process and labour follow the selected factory scenario. Overhead is 22.5% of forecast direct cost.")}</article>`;
}
function quoteResult(){
 const [c,s]=pricingCosts();
 if(state.offer==="" || Number(state.offer)<=0)return `<p class="callout compact">Minimum to cover both scenarios <strong>${eur(Math.max(quote(c),quote(s)))}/unit</strong></p>`;
 const offer=Number(state.offer);
 const checks=[["Central",c],["Stress",s]].map(([label,cost])=>({label,cost,minimum:quote(cost)}));
 const status=checks.map(({label,minimum})=>offer>=minimum?`${label} meets target`:`${label} needs ${eur(minimum-offer)} more`).join(" · ");
 return `<p class="decision-summary ${checks.every(x=>offer>=x.minimum)?"down":"up"}">${status}</p>${table(["Scenario","Minimum / unit","Margin"],checks.map(({label,cost,minimum})=>[label,eur(minimum),((1-cost/offer)*100).toFixed(2)+"%"]))}`;
}
function quotePage(){
 const [central,stress]=pricingCosts(),c=quote(central),s=quote(stress);
 return `<div class="view-heading"><h2>Quote review</h2><p class="sub">Test a fixed-price offer against your target margin.</p></div>
 <div class="split quote-layout">
 <section class="card quote-settings"><h3>Quote basis</h3><div class="filters">${product()}<label>Target gross margin (%)<input data-key="margin" type="number" min="0" max="95" value="${state.margin}"></label><label>Cost-risk scenario<select data-key="stress">${options(stressNames,state.stress)}</select></label></div>
 <dl class="quote-thresholds"><div><dt>Central quote</dt><dd>${eur(c)}</dd></div><div><dt>Stress quote</dt><dd>${eur(s)}</dd></div><div><dt>Price buffer</dt><dd>${eur(s-c)}</dd></div></dl>
 ${note("Pricing basis","Minimum price equals forecast cost divided by one minus target gross margin. The price buffer is the difference between the stress and central thresholds. Copper-only stress uses copper’s upper forecast. All-material upper stress uses each material’s upper forecast. The resulting unit costs carry no product-level probability.")}</section>
 <section class="card quote-decision"><h3>Quote decision</h3><label>Customer offer (€ per unit)<input id="offer" type="number" min=".01" step=".01" value="${state.offer}" placeholder="Enter price"></label><div id="quote-result">${quoteResult()}</div>${saveQuotePanel()}</section></div>`;
}
const markets={
 "France":["Binding · January 2026","EU commissioning restriction for in-scope medium-voltage switchgear up to 24 kV.","https://eur-lex.europa.eu/eli/reg/2024/573/oj/eng"],
 "Germany":["Binding · January 2026","Check site commissioning date and any exemption under the EU rule.","https://eur-lex.europa.eu/eli/reg/2024/573/oj/eng"],
 "California":["Binding · January 2025","Acquisition restriction for covered aboveground 24 kV equipment.","https://ww2.arb.ca.gov/sites/default/files/barcu/board/15day/sf6/fro.pdf"],
 "Great Britain":["Indicative · 2028–29","DESNZ research roadmap for new equipment up to 24 kV.","https://www.gov.uk/government/publications/pathways-to-sf6-free-distribution-networks"],
 "Japan":["No verified entry","Check the local regulator for applicable rules and proposals.",""]
};
function negotiationRange(){
 const costs=products.map((_,p)=>state.negotiation?stressCost(p):breakdown(p).at(-1));
 const profit=quote(costs[0])-costs[0];
 const floor=Math.ceil((costs[1]+profit)*100-1e-8)/100;
 const target=quote(costs[1]);
 const profitCell=value=>`<td class="${value>0?"down":value<0?"up":""}">${signed(Math.round(value*100)/100)}</td>`;
 const rows=[["Preserve RM6 gross profit",floor],["Apply target gross margin",target]].map(([label,price])=>{
  const gross=price-costs[1];
  return [label,eur(price),((gross/price)*100).toFixed(2)+"%",eur(gross),profitCell(gross-profit),profitCell(price-target)];
 });
 return `<section class="card negotiation"><div class="page-bar"><div><h3>AirSeT negotiation range</h3><p class="sub">EUR per unit · ${state.margin}% target gross margin</p></div><label>Cost basis<select data-key="negotiation">${options(["Central",stressNames[state.stress]],state.negotiation)}</select></label></div>
 <div class="callout">${floor<=target?`<strong>${eur(floor)}–${eur(target)}/unit</strong> preserves at least RM6’s modeled gross profit of <strong>${eur(profit)}/unit</strong> through the target-margin quote.`:"The equal-profit price is above the target-margin quote for this cost basis."}</div>
 ${table(["AirSeT pricing option","Quote / unit","Gross margin","Gross profit / unit","Profit change vs RM6","Profit change vs AirSeT target"],rows)}</section>`;
}
function adoption(){
 const q=products.map((_,p)=>[quote(breakdown(p).at(-1)),quote(stressCost(p))]),m=markets[state.market];
 return `<h2>AirSeT adoption</h2><p class="sub">Screen the customer’s installation location for 24 kV switchgear.</p>
 <details class="card commercial-detail"><summary>Modeled quote comparison · ${state.margin}% target margin</summary> <div class="split"><article class="card">${table(["Product","Central quote","Stress quote"],products.map((p,i)=>[p,...q[i].map(eur)]))}</article>
 ${metric("AirSeT premium · central",eur(q[1][0]-q[0][0]),"","accent")}</div>
</details>
 ${negotiationRange()}
 <div class="split market-layout"> <article class="card market-lookup"><h3>Customer operating market</h3><label>Installation location<select data-key="market">${Object.keys(markets).map(x=>`<option ${x===state.market?"selected":""}>${x}</option>`).join("")}</select></label><p class="callout compact"><strong>${m[0]}</strong></p><p class="compact">${m[1]}</p>${m[2]?`<p class="compact section-gap"><a href="${m[2]}" target="_blank" rel="noopener">View source</a></p>`:""}</article>
<article class="card map-card"><h3>Where to prioritize AirSeT</h3>
 <label class="horizon-label" for="market-years">Asset planning horizon <output id="years-value" for="market-years">${state.years} years</output></label>
 <input id="market-years" data-key="years" type="range" min="1" max="50" value="${state.years}" style="--progress:${rangeProgress()}%">
 <div class="range-labels"><span>1 year</span><span>50 years</span></div>
 <div class="map-frame"><img id="market-map" class="map" src="${marketMapSource()}" alt="Regulatory map of the EU, California and Great Britain"></div>
 <ul class="map-legend"><li class="in-force">In force</li><li class="watch">Transition watch</li><li class="outside">Outside planning window</li><li class="unreviewed">Unreviewed</li></ul></article>
</div>${strategyPanel()}
`;
}
function evidence(){
 return `<h2>Evidence &amp; assumptions</h2><p class="sub">Sources and assumptions used in the decision views.</p><article class="card">
 ${table(["Layer","Basis"],[["Material forecasts","Local 3-, 6- and 9-month model outputs"],["Unit cost","Local BOM and factory cost scenarios · "+receivedModel.electricitySource],["Overhead","22.5% of forecast direct cost"],["Commercial quote","Cost divided by one minus target gross margin"],["Regulatory screening","EU, California and Great Britain public sources"]])}
 ${note("Forecast uncertainty","Stress scenarios show cost sensitivity. A calibrated joint product-level P90 would require matched historical material forecast errors.")}${note("Prototype scope","The web app reads a local export from the Parquet and available factory inputs.")}</article>`;
}
function rangeProgress(){return (state.years-1)/49*100;}
function marketMapSource(){
 const [year,month]=liveCase().targetMonths.at(-1).split("-").map(Number);
 const cutoff=new Date(Date.UTC(year+state.years,month-1,1));
 return cutoff>=new Date("2028-01-01")?"market-map.svg?v=4":"market-map-outside.svg?v=4";
}
function render(){
 const controlBar=document.querySelector(".controls");
 controlBar.hidden=[4,5].includes(state.page);
 controlBar.dataset.view=state.page;
 $("context").hidden=[0,4,5].includes(state.page);
 const live=liveCase();
 $("context").textContent=`${live.model} · Origins ${live.originMonths.join(", ")} · Target months ${live.targetMonths.join(", ")} · EUR per unit`;
 renderNotice();
 const order=[...roles[workflow.role].pages,...names.keys()].filter((page,index,all)=>all.indexOf(page)===index);
 $("tabs").innerHTML=order.map(i=>`<button data-page="${i}" ${state.page===i?'aria-current="page"':""}>${names[i]}</button>`).join("");
 $("view").innerHTML=[purchasing,outlook,quotePage,adoption,evidence,quoteOverview][state.page]();
 enhanceSelects();
 document.querySelectorAll("[data-month]").forEach(b=>b.setAttribute("aria-pressed",String(+b.dataset.month===state.horizon)));
}
$("tabs").addEventListener("click",e=>{if(e.target.dataset.page!==undefined){visitPage(+e.target.dataset.page);$("tabs").querySelector("[aria-current]").focus();}});
$("horizons").addEventListener("click",e=>{if(e.target.dataset.month){state.horizon=+e.target.dataset.month;render();}});
["basis","factory"].forEach(id=>$(id).addEventListener("change",render));
$("view").addEventListener("change",e=>{
 if(e.target.dataset.material){
  state.materials=Array.from($("view").querySelectorAll("[data-material]:checked"),box=>box.dataset.material);
  $("purchasing-chart").innerHTML=purchasingChart();
  return;
 }
 const key=e.target.dataset.key;if(!key||key==="years"||e.target.hasAttribute("data-workflow"))return;state[key]=key==="market"?e.target.value:key==="margin"?Math.min(95,Math.max(0,Number(e.target.value))):Number(e.target.value);render();$("view").querySelector(`[data-key="${key}"]`)?.focus();});
$("view").addEventListener("input",e=>{
 if(e.target.id==="offer"){state.offer=e.target.value;workflow.review=null;$("quote-result").innerHTML=quoteResult();}
 if(e.target.id==="market-years"){
  state.years=Number(e.target.value);
  $("years-value").textContent=state.years+(state.years===1?" year":" years");
  e.target.style.setProperty("--progress",rangeProgress()+"%");
  const map=$("market-map"),source=marketMapSource();
  if(map.getAttribute("src")!==source)map.setAttribute("src",source);
 }
});
if(!receivedModel){
 $("role-picker").textContent="Local model outputs could not be loaded. Check the terminal and restart the preview.";
}else{
 startWorkflow();
}
