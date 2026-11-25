"use strict";

// Keep each select as the source of truth and style its open menu consistently.
function enhanceSelects(){
 if(!HTMLElement.prototype.showPopover)return;
 document.querySelectorAll("#workspace select").forEach(select=>{
  if(select.nextElementSibling?.classList.contains("select-ui")){
   const trigger=select.nextElementSibling.querySelector(".select-trigger");
   trigger.querySelector(".select-value").textContent=select.selectedOptions[0].textContent;
   trigger.setAttribute("aria-label",trigger.dataset.label+": "+select.selectedOptions[0].textContent);
   return;
  }
  const label=select.closest("label");
  const name=label?.firstChild?.textContent.trim()||"Select option";
  const wrapper=document.createElement("span");
  wrapper.className="select-ui";
  const trigger=document.createElement("button");
  trigger.type="button";
  trigger.className="select-trigger";
  trigger.setAttribute("aria-haspopup","listbox");
  trigger.setAttribute("aria-expanded","false");
  trigger.dataset.label=name;
  trigger.setAttribute("aria-label",name+": "+select.selectedOptions[0].textContent);
  const value=document.createElement("span");
  value.className="select-value";
  value.textContent=select.selectedOptions[0].textContent;
  trigger.append(value);
  const menu=document.createElement("div");
  menu.className="select-menu";
  menu.setAttribute("popover","auto");
  menu.setAttribute("role","listbox");
  menu.setAttribute("aria-label",name);
  const options=Array.from(select.options,(option,index)=>{
   const item=document.createElement("button");
   item.type="button";
   item.setAttribute("role","option");
   item.textContent=option.textContent;
   item.addEventListener("click",()=>{
    menu.hidePopover();
    select.selectedIndex=index;
    select.dispatchEvent(new Event("change",{bubbles:true}));
    const key=select.dataset.key;
    const replacement=key?document.querySelector(`#view select[data-key="${key}"]`):select;
    replacement?.nextElementSibling?.querySelector("button")?.focus();
   });
   return item;
  });
  menu.append(...options);
  const show=()=>{
   const box=trigger.getBoundingClientRect();
   const height=Math.min(260,options.length*38+12);
   const below=window.innerHeight-box.bottom;
   menu.style.left=box.left+"px";
   menu.style.width=box.width+"px";
   menu.style.top=(below<height+8&&box.top>height+8?box.top-height-6:box.bottom+6)+"px";
   options.forEach((option,i)=>option.setAttribute("aria-selected",String(i===select.selectedIndex)));
   menu.showPopover();
   options[select.selectedIndex]?.focus({preventScroll:true});
  };
  trigger.addEventListener("click",()=>menu.matches(":popover-open")?menu.hidePopover():show());
  trigger.addEventListener("keydown",e=>{
   if(e.key==="ArrowDown"||e.key==="ArrowUp"){e.preventDefault();show();}
  });
  menu.addEventListener("toggle",()=>trigger.setAttribute("aria-expanded",String(menu.matches(":popover-open"))));
  menu.addEventListener("keydown",e=>{
   const index=options.indexOf(document.activeElement);
   if(e.key==="Escape"){e.preventDefault();menu.hidePopover();trigger.focus();}
   if(e.key==="Tab"){menu.hidePopover();trigger.focus();}
   const step={ArrowUp:-1,ArrowDown:1}[e.key];
   if(step){e.preventDefault();options[(index+step+options.length)%options.length]?.focus();}
   if(e.key==="Home"||e.key==="End"){e.preventDefault();options[e.key==="Home"?0:options.length-1]?.focus();}
   if(e.key.length===1&&/\w/.test(e.key)){
    const rotated=[...options.slice(index+1),...options.slice(0,index+1)];
    rotated.find(option=>option.textContent.toLowerCase().startsWith(e.key.toLowerCase()))?.focus();
   }
  });
  wrapper.append(trigger,menu);
  select.after(wrapper);
  select.hidden=true;
 });
}
